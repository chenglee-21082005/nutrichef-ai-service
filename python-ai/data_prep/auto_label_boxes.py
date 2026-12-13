"""Tự động gán nhãn bounding box sát vật thể (Tight Auto-Labeling) cho ảnh nguyên liệu chưa có .txt.

Hỗ trợ 2 chế độ:
1. OpenCV GrabCut + HSV/Edge Saliency (`detect_tight_boxes_cv`):
   - Tách nền thông minh quanh viền ảnh (border background prior) + vùng màu/biên nổi bật.
   - Bám sát vật thể hơn nhiều so với khung cố định 0.8x0.8, và hỗ trợ bắt nhiều đối tượng tách biệt
     cùng lớp trong 1 ảnh (vd: 3 quả cà chua, 4 củ tỏi nằm rời nhau).
2. Zero-shot YOLO-World (`--use-yolo-world`):
   - Dùng `yolov8s-worldv2.pt` (Ultralytics) với prompt tiếng Anh của từng lớp để định vị chính xác
     mọi đối tượng trong ảnh (tự fallback về GrabCut nếu không bắt được box).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

PYTHON_AI_ROOT = Path(__file__).resolve().parents[1]
if str(PYTHON_AI_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_AI_ROOT))

from data_prep.dataset_common import IMAGE_EXTS, PROJECT_ROOT, load_dataset_sources  # noqa: E402
from image_processing.pipeline import (  # noqa: E402
    HAS_CV2,
    detect_edges_canny,
    extract_roi_contours,
    load_image_rgb,
    segment_foreground_hsv,
)

if HAS_CV2:
    import cv2  # type: ignore
else:
    cv2 = None  # type: ignore


def xyxy_to_yolo_tuple(
    box: list[int] | tuple[int, int, int, int],
    width: int,
    height: int,
) -> tuple[float, float, float, float]:
    """Chuyển [x1, y1, x2, y2] sang chuẩn YOLO (cx, cy, bw, bh) thuộc [0, 1]."""
    x1, y1, x2, y2 = box
    x1 = max(0, min(width - 1, int(x1)))
    y1 = max(0, min(height - 1, int(y1)))
    x2 = max(x1 + 1, min(width, int(x2)))
    y2 = max(y1 + 1, min(height, int(y2)))

    bw = max(1.0, float(x2 - x1))
    bh = max(1.0, float(y2 - y1))
    cx = (x1 + x2) / (2.0 * max(width, 1))
    cy = (y1 + y2) / (2.0 * max(height, 1))
    nw = bw / max(width, 1)
    nh = bh / max(height, 1)
    return (
        round(min(max(cx, 0.0), 1.0), 6),
        round(min(max(cy, 0.0), 1.0), 6),
        round(min(max(nw, 0.02), 1.0), 6),
        round(min(max(nh, 0.02), 1.0), 6),
    )


def _grabcut_foreground_mask(image_rgb: np.ndarray, max_dim: int = 200) -> np.ndarray | None:
    """Chạy GrabCut nhanh trên ảnh thu nhỏ để tách nền sát vật thể rồi phóng lại kích thước gốc."""
    if not HAS_CV2 or cv2 is None:
        return None

    h, w = image_rgb.shape[:2]
    if h < 32 or w < 32:
        return None

    scale = min(1.0, float(max_dim) / max(h, w))
    sw = max(32, int(round(w * scale)))
    sh = max(32, int(round(h * scale)))
    small = cv2.resize(image_rgb, (sw, sh), interpolation=cv2.INTER_AREA) if scale < 1.0 else image_rgb.copy()
    bgr = cv2.cvtColor(small, cv2.COLOR_RGB2BGR)

    # Khởi tạo mặt nạ GrabCut: viền ngoài 4% là chắc chắn nền, bên trong dùng gợi ý HSV + biên
    mask = np.full((sh, sw), cv2.GC_PR_BGD, dtype=np.uint8)
    margin_x = max(2, int(round(sw * 0.04)))
    margin_y = max(2, int(round(sh * 0.04)))
    mask[:margin_y, :] = cv2.GC_BGD
    mask[sh - margin_y :, :] = cv2.GC_BGD
    mask[:, :margin_x] = cv2.GC_BGD
    mask[:, sw - margin_x :] = cv2.GC_BGD

    hsv_mask = segment_foreground_hsv(small)
    edges = detect_edges_canny(small, low_thresh=45, high_thresh=135)
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    edge_filled = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, k_close, iterations=2)
    cue_fg = ((hsv_mask > 0) | (edge_filled > 0))
    cue_fg[:margin_y, :] = False
    cue_fg[sh - margin_y :, :] = False
    cue_fg[:, :margin_x] = False
    cue_fg[:, sw - margin_x :] = False

    fg_ratio = float(np.count_nonzero(cue_fg)) / max(float(sw * sh), 1.0)
    if 0.03 <= fg_ratio <= 0.88:
        mask[cue_fg] = cv2.GC_PR_FGD
        # Vùng lõi trung tâm có xác suất foreground cao hơn
        cy1, cy2 = int(sh * 0.2), int(sh * 0.8)
        cx1, cx2 = int(sw * 0.2), int(sw * 0.8)
        core = cue_fg[cy1:cy2, cx1:cx2]
        if np.count_nonzero(core) > 20:
            sub = mask[cy1:cy2, cx1:cx2]
            sub[core] = cv2.GC_FGD
            mask[cy1:cy2, cx1:cx2] = sub
        mode = cv2.GC_INIT_WITH_MASK
        rect = (margin_x, margin_y, sw - 2 * margin_x, sh - 2 * margin_y)
    else:
        mode = cv2.GC_INIT_WITH_RECT
        rect = (margin_x, margin_y, sw - 2 * margin_x, sh - 2 * margin_y)

    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(bgr, mask, rect, bgd_model, fgd_model, 2, mode)
    except Exception:
        return None

    fg_small = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg_small = cv2.morphologyEx(fg_small, cv2.MORPH_OPEN, kernel, iterations=1)
    fg_small = cv2.morphologyEx(fg_small, cv2.MORPH_CLOSE, kernel, iterations=2)

    if scale < 1.0:
        fg_full = cv2.resize(fg_small, (w, h), interpolation=cv2.INTER_NEAREST)
    else:
        fg_full = fg_small
    return fg_full


def detect_tight_boxes_cv(
    image_rgb: np.ndarray,
    max_boxes: int = 4,
    min_area_ratio: float = 0.025,
) -> list[list[int]]:
    """Tự động tìm bounding box sát đối tượng bằng GrabCut kết hợp HSV + Contours.

    Trả về danh sách box [x1, y1, x2, y2].
    """
    h, w = image_rgb.shape[:2]
    img_area = float(max(h * w, 1))

    # Ưu tiên GrabCut để ôm sát vật thể (đặc biệt tốt với ảnh nền sáng / bàn bếp)
    gc_mask = _grabcut_foreground_mask(image_rgb)
    rois: list[list[int]] = []
    if gc_mask is not None:
        fg_ratio = float(np.count_nonzero(gc_mask)) / img_area
        if 0.03 <= fg_ratio <= 0.94:
            rois = extract_roi_contours(gc_mask, min_area_ratio=min_area_ratio, max_rois=max_boxes)

    # Fallback sang phân đoạn HSV cổ điển nếu GrabCut không ra vùng rõ
    if not rois:
        hsv_mask = segment_foreground_hsv(image_rgb)
        rois = extract_roi_contours(hsv_mask, min_area_ratio=min_area_ratio, max_rois=max_boxes)

    # Giữ các ROI có diện tích đủ đáng kể so với ROI chính để tránh nhiễu nền nhỏ
    if len(rois) > 1:
        primary_area = float((rois[0][2] - rois[0][0]) * (rois[0][3] - rois[0][1]))
        filtered = [rois[0]]
        for box in rois[1:]:
            area = float((box[2] - box[0]) * (box[3] - box[1]))
            if area >= max(primary_area * 0.18, img_area * min_area_ratio):
                filtered.append(box)
        rois = filtered[:max_boxes]

    if not rois:
        # Cận cảnh phủ kín khung hình -> lấy khung sát 88% tâm ảnh
        mx = int(round(w * 0.06))
        my = int(round(h * 0.06))
        return [[mx, my, max(mx + 1, w - mx), max(my + 1, h - my)]]

    return rois


def extract_foreground_rgba(
    image_rgb: np.ndarray,
    bbox_xyxy: list[int] | None = None,
    feather_px: int = 3,
    use_grabcut: bool = False,
) -> np.ndarray:
    """Tách vật thể nguyên liệu thành ảnh RGBA (kèm mặt nạ làm mềm viền) tốc độ cao để ghép đa nguyên liệu."""
    h, w = image_rgb.shape[:2]
    if bbox_xyxy is not None:
        x1 = max(0, min(w - 1, int(bbox_xyxy[0])))
        y1 = max(0, min(h - 1, int(bbox_xyxy[1])))
        x2 = max(x1 + 1, min(w, int(bbox_xyxy[2])))
        y2 = max(y1 + 1, min(h, int(bbox_xyxy[3])))
        crop = image_rgb[y1:y2, x1:x2]
    else:
        crop = image_rgb

    ch, cw = crop.shape[:2]
    alpha: np.ndarray | None = None

    # 1. Tách nền đồng nhất nhanh (nền trắng / nền bàn trơn quanh viền bbox)
    border_pixels = np.concatenate(
        [crop[0, :, :], crop[-1, :, :], crop[:, 0, :], crop[:, -1, :]], axis=0
    ).astype(np.float32)
    bg_color = np.median(border_pixels, axis=0)
    bg_std = float(border_pixels.std())
    if bg_std < 34.0:
        dist = np.linalg.norm(crop.astype(np.float32) - bg_color[None, None, :], axis=-1)
        mask_u8 = np.where(dist > 24.0, 255, 0).astype(np.uint8)
        if HAS_CV2 and cv2 is not None:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, k, iterations=2)
            mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, k, iterations=1)
        fg_ratio = float(np.count_nonzero(mask_u8)) / max(float(ch * cw), 1.0)
        if 0.20 <= fg_ratio <= 0.96:
            alpha = mask_u8

    # 2. Tách nền theo HSV + Morphology khi nền phức tạp hơn
    if alpha is None:
        hsv_mask = segment_foreground_hsv(crop)
        fg_ratio = float(np.count_nonzero(hsv_mask)) / max(float(ch * cw), 1.0)
        if 0.25 <= fg_ratio <= 0.94:
            alpha = hsv_mask

    # 3. Tùy chọn GrabCut nếu được bật tường minh
    if alpha is None and use_grabcut:
        gc_mask = _grabcut_foreground_mask(crop, max_dim=160)
        if gc_mask is not None:
            fg_ratio = float(np.count_nonzero(gc_mask)) / max(float(ch * cw), 1.0)
            if 0.20 <= fg_ratio <= 0.95:
                alpha = gc_mask

    # 4. Fallback: mặt nạ bo góc mềm (superellipse) để không bị viền vuông cứng
    if alpha is None:
        yy, xx = np.ogrid[:ch, :cw]
        ny = (yy - (ch - 1) / 2.0) / max(ch / 2.0, 1.0)
        nx = (xx - (cw - 1) / 2.0) / max(cw / 2.0, 1.0)
        r4 = (np.abs(nx) ** 4) + (np.abs(ny) ** 4)
        alpha = np.clip((1.05 - r4) * 6.0, 0.0, 1.0)
        alpha = (alpha * 255.0).astype(np.uint8)

    if feather_px > 0 and HAS_CV2 and cv2 is not None:
        ksize = feather_px * 2 + 1
        alpha = cv2.GaussianBlur(alpha, (ksize, ksize), 0)

    rgba = np.dstack([crop, alpha])
    return rgba


class YoloWorldAutoLabeler:
    """Bộ tự gán nhãn zero-shot bằng YOLO-World (nếu cài ultralytics + tải được weights)."""

    def __init__(self, weights: str = "yolov8s-worldv2.pt", conf: float = 0.22) -> None:
        from ultralytics import YOLOWorld  # type: ignore

        self.model = YOLOWorld(weights)
        self.conf = conf
        self._last_prompts: tuple[str, ...] = ()

    def detect_boxes(
        self,
        image_rgb: np.ndarray,
        prompts: list[str],
        max_boxes: int = 8,
    ) -> list[list[int]]:
        clean_prompts = tuple(dict.fromkeys(p.strip() for p in prompts if p and p.strip()))
        if not clean_prompts:
            return []
        if clean_prompts != self._last_prompts:
            self.model.set_classes(list(clean_prompts))
            self._last_prompts = clean_prompts

        img_bgr = image_rgb[:, :, ::-1].copy()
        results = self.model.predict(source=img_bgr, conf=self.conf, iou=0.45, verbose=False)
        scored: list[tuple[float, list[int]]] = []
        for res in results:
            boxes = getattr(res, "boxes", None)
            if boxes is None:
                continue
            for box in boxes:
                score = float(box.conf[0])
                x1, y1, x2, y2 = [int(round(v)) for v in box.xyxy[0].tolist()]
                if (x2 - x1) >= 16 and (y2 - y1) >= 16:
                    scored.append((score, [x1, y1, x2, y2]))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [b for _, b in scored[:max_boxes]]


def auto_label_raw_directory(
    raw_dir: Path,
    use_yolo_world: bool = False,
    yolo_world_weights: str = "yolov8s-worldv2.pt",
    overwrite_existing: bool = False,
    max_boxes: int = 5,
) -> dict[str, Any]:
    """Quét toàn bộ raw_dir và sinh file .txt chuẩn YOLO cho các ảnh chưa có nhãn bbox."""
    sources_cfg = load_dataset_sources()
    world_labeler = None
    if use_yolo_world:
        try:
            world_labeler = YoloWorldAutoLabeler(weights=yolo_world_weights)
            print(f"Đã nạp YOLO-World ({yolo_world_weights}) cho auto-labeling.", flush=True)
        except Exception as exc:
            print(f"⚠️ Không nạp được YOLO-World ({exc}), dùng GrabCut/HSV auto-label.", flush=True)

    labeled_world = 0
    labeled_cv = 0
    skipped_existing = 0
    per_class: dict[str, int] = {}

    for cls in sources_cfg.get("sources", []):
        slug = cls["slug"]
        cid = int(cls["id"])
        cls_dir = raw_dir / slug
        if not cls_dir.exists():
            continue

        # Prompt tiếng Anh ưu tiên các alias đầu tiên
        prompts = [a for a in cls.get("external_aliases", []) if a.isascii()][:3]
        if not prompts:
            prompts = [cls["slug"].replace("_", " ")]

        count_cls = 0
        for img_path in sorted(cls_dir.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTS:
                continue
            txt_path = img_path.with_suffix(".txt")
            if txt_path.exists() and not overwrite_existing:
                skipped_existing += 1
                continue

            try:
                img_rgb = load_image_rgb(img_path)
            except Exception:
                continue
            h, w = img_rgb.shape[:2]

            boxes_xyxy: list[list[int]] = []
            used_world = False
            if world_labeler is not None:
                boxes_xyxy = world_labeler.detect_boxes(img_rgb, prompts=prompts, max_boxes=max_boxes)
                if boxes_xyxy:
                    used_world = True

            if not boxes_xyxy:
                boxes_xyxy = detect_tight_boxes_cv(img_rgb, max_boxes=max_boxes)

            lines = []
            for box in boxes_xyxy:
                cx, cy, bw, bh = xyxy_to_yolo_tuple(box, w, h)
                lines.append(f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

            if lines:
                txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
                count_cls += 1
                if used_world:
                    labeled_world += 1
                else:
                    labeled_cv += 1

        if count_cls > 0:
            per_class[cls["name_vi"]] = count_cls

    return {
        "status": "success",
        "labeled_yolo_world": labeled_world,
        "labeled_grabcut_cv": labeled_cv,
        "skipped_existing": skipped_existing,
        "classes_updated": len(per_class),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Tự động gán nhãn bounding box sát vật thể cho dataset/raw")
    parser.add_argument("--raw-dir", type=Path, default=PROJECT_ROOT / "dataset" / "raw")
    parser.add_argument("--use-yolo-world", action="store_true", help="Dùng YOLO-World zero-shot detector")
    parser.add_argument("--world-weights", type=str, default="yolov8s-worldv2.pt")
    parser.add_argument("--overwrite", action="store_true", help="Ghi đè cả các file .txt hiện có")
    parser.add_argument("--max-boxes", type=int, default=5)
    args = parser.parse_args()

    summary = auto_label_raw_directory(
        raw_dir=args.raw_dir,
        use_yolo_world=args.use_yolo_world,
        yolo_world_weights=args.world_weights,
        overwrite_existing=args.overwrite,
        max_boxes=args.max_boxes,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
