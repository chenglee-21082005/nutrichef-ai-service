"""Bộ lọc chất lượng ảnh training theo tiêu chí Xử lý ảnh:
1. Rõ nét (Laplacian Variance >= ngưỡng).
2. Đủ sáng & tương phản hợp lý (không cháy sáng, không quá tối).
3. Không lẫn vật thể khác / không ảnh mâm cơm chín / không sạp chợ rối nền:
   - Với ảnh thu thập web: lọc tiêu đề không chứa từ khóa món nấu sẵn/người/tranh vẽ,
     kiểm tra phân đoạn HSV + Morphology + Contours có 1 vùng chủ thể rõ ràng.
   - Với ảnh có sẵn nhãn bbox (Open Images / Roboflow): lọc bỏ box quá nhỏ, bị che khuất,
     hoặc cắt gọn (isolate crop) quanh đối tượng chính để loại bỏ vật thể nền không liên quan.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

PYTHON_AI_ROOT = Path(__file__).resolve().parents[1]
if str(PYTHON_AI_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_AI_ROOT))

from data_prep.dataset_common import IMAGE_EXTS, PROJECT_ROOT, load_dataset_sources  # noqa: E402
from image_processing.pipeline import (  # noqa: E402
    assess_image_quality,
    detect_edges_canny,
    extract_roi_contours,
    load_image_rgb,
    segment_foreground_hsv,
)

EXCLUDED_SINGLE_WORDS = {
    "soup",
    "stew",
    "curry",
    "salad",
    "cooked",
    "fried",
    "grilled",
    "roasted",
    "baked",
    "braised",
    "sauteed",
    "barbecue",
    "bbq",
    "tempura",
    "sushi",
    "sashimi",
    "ramen",
    "pho",
    "mapo",
    "octopus",
    "zucchini",
    "courgette",
    "toadstool",
    "amanita",
    "boletus",
    "portobello",
    "chanterelle",
    "aquarium",
    "underwater",
    "coral",
    "reef",
    "halloween",
    "restaurant",
    "supermarket",
    "illustration",
    "drawing",
    "sketch",
    "diagram",
    "chart",
    "infographic",
    "painting",
    "watercolor",
    "cartoon",
    "vector",
    "logo",
    "icon",
    "banner",
    "poster",
    "collage",
    "menu",
    "portrait",
    "chef",
    "woman",
    "man",
}

EXCLUDED_PHRASES = (
    "noodle soup",
    "stir fry",
    "deep fried",
    "fried tofu",
    "mapo tofu",
    "fried calamari",
    "grilled squid",
    "wild mushroom",
    "forest mushroom",
    "poisonous mushroom",
    "carved pumpkin",
    "jack o lantern",
    "grocery store",
    "market stall",
    "street food",
    "cooking class",
    "person holding",
    "man holding",
    "woman holding",
)


def is_clean_title_or_url(title_or_url: str) -> bool:
    """Kiểm tra tên file/tiêu đề không phải món ăn chế biến sẵn, tranh vẽ, người hay quầy chợ."""
    tokens = re.split(r"[^a-z0-9]+", str(title_or_url or "").lower())
    token_set = set(tokens)
    if token_set & EXCLUDED_SINGLE_WORDS:
        return False
    normalized_text = " ".join(t for t in tokens if t)
    return not any(phrase in normalized_text for phrase in EXCLUDED_PHRASES)


def parse_yolo_txt(txt_path: Path) -> list[tuple[int, float, float, float, float]]:
    boxes: list[tuple[int, float, float, float, float]] = []
    if not txt_path.exists():
        return boxes
    for line in txt_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        try:
            cid = int(float(parts[0]))
            cx, cy, bw, bh = [float(x) for x in parts[1:]]
        except ValueError:
            continue
        if 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0:
            boxes.append((cid, cx, cy, bw, bh))
    return boxes


def evaluate_image_purity(
    image_rgb: np.ndarray,
    boxes: list[tuple[int, float, float, float, float]] | None = None,
    min_sharpness: float = 55.0,
    min_resolution: int = 224,
) -> tuple[bool, str, dict[str, Any]]:
    """Đánh giá 1 ảnh có đủ rõ nét và sạch nền (không lẫn nhiều vật thể) hay không."""
    h, w = image_rgb.shape[:2]
    if h < min_resolution or w < min_resolution:
        return False, "low_resolution", {"width": w, "height": h}

    quality = assess_image_quality(image_rgb)
    if quality["sharpness_laplacian"] < min_sharpness:
        return False, "blurry_low_sharpness", quality
    if quality["brightness_mean"] < 38.0:
        return False, "too_dark", quality
    if quality["brightness_mean"] > 232.0:
        return False, "overexposed", quality
    if quality["contrast_std"] < 18.0:
        return False, "low_contrast", quality

    if boxes:
        if len(boxes) > 15:
            return False, "too_many_objects", {**quality, "box_count": len(boxes)}
        max_box_area = max(bw * bh for _, _, _, bw, bh in boxes)
        if max_box_area < 0.02:
            return False, "tiny_object_box", {**quality, "max_box_area": round(max_box_area, 4)}
        return True, "ok", {**quality, "box_count": len(boxes)}

    # Ảnh web chưa có bbox: phân tích tiền cảnh bằng HSV + Morphology + Contours
    mask = segment_foreground_hsv(image_rgb)
    rois = extract_roi_contours(mask, min_area_ratio=0.015, max_rois=12)
    img_area = float(h * w)
    fg_ratio = float(np.count_nonzero(mask)) / max(img_area, 1.0)
    if not rois:
        # Ảnh chụp cận cảnh phủ kín khung hình (trứng, bún tươi, đậu phụ, rau bó...)
        if fg_ratio >= 0.45:
            return True, "ok", {**quality, "primary_ratio": round(fg_ratio, 3), "closeup_fullframe": True}
        # Nguyên liệu màu trắng/nhạt trên nền sáng (đậu phụ, bún tươi, nấm kim châm, giá đỗ, tỏi)
        edges = detect_edges_canny(image_rgb, low_thresh=40, high_thresh=120)
        edge_ratio = float(np.count_nonzero(edges)) / max(img_area, 1.0)
        if edge_ratio >= 0.012 and quality["contrast_std"] >= 20.0:
            return True, "ok", {**quality, "edge_ratio": round(edge_ratio, 4), "pale_subject": True}
        return False, "no_clear_foreground", quality

    roi_areas = [float((x2 - x1) * (y2 - y1)) for x1, y1, x2, y2 in rois]
    primary_ratio = roi_areas[0] / img_area
    total_roi_area = sum(roi_areas)
    dominance = roi_areas[0] / max(total_roi_area, 1.0)
    large_rois = sum(1 for area in roi_areas if (area / img_area) >= 0.06)

    if primary_ratio < 0.06:
        return False, "object_too_small", {**quality, "primary_ratio": round(primary_ratio, 3)}
    if large_rois >= 4 and dominance < 0.42:
        return False, "cluttered_multi_object", {
            **quality,
            "large_rois": large_rois,
            "dominance": round(dominance, 3),
        }

    return True, "ok", {
        **quality,
        "primary_ratio": round(primary_ratio, 3),
        "dominance": round(dominance, 3),
    }


def isolate_small_bbox_crop(
    image_rgb: np.ndarray,
    boxes: list[tuple[int, float, float, float, float]],
    pad_ratio: float = 0.16,
    min_crop_size: int = 224,
) -> tuple[np.ndarray, list[tuple[int, float, float, float, float]], bool]:
    """Nếu ảnh có 1 đối tượng chính nhỏ nằm giữa nền rộng dễ lẫn vật thể khác,
    cắt gọn quanh đối tượng chính (kèm lề 16%) và cập nhật lại tọa độ YOLO.
    """
    if not boxes:
        return image_rgb, boxes, False

    h, w = image_rgb.shape[:2]
    # Tìm box lớn nhất làm đối tượng chính
    primary = max(boxes, key=lambda b: b[3] * b[4])
    _, pcx, pcy, pbw, pbh = primary
    if (pbw * pbh) >= 0.42:
        return image_rgb, boxes, False

    px1 = (pcx - pbw / 2.0) * w
    py1 = (pcy - pbh / 2.0) * h
    px2 = (pcx + pbw / 2.0) * w
    py2 = (pcy + pbh / 2.0) * h

    box_w = max(1.0, px2 - px1)
    box_h = max(1.0, py2 - py1)
    pad_x = max(24.0, box_w * pad_ratio)
    pad_y = max(24.0, box_h * pad_ratio)

    cx1 = max(0, int(round(px1 - pad_x)))
    cy1 = max(0, int(round(py1 - pad_y)))
    cx2 = min(w, int(round(px2 + pad_x)))
    cy2 = min(h, int(round(py2 + pad_y)))

    # Mở rộng đối xứng nếu vùng cắt nhỏ hơn min_crop_size nhưng ảnh gốc đủ lớn
    if (cx2 - cx1) < min_crop_size and w >= min_crop_size:
        deficit = min_crop_size - (cx2 - cx1)
        cx1 = max(0, cx1 - deficit // 2)
        cx2 = min(w, cx1 + min_crop_size)
        cx1 = max(0, cx2 - min_crop_size)
    if (cy2 - cy1) < min_crop_size and h >= min_crop_size:
        deficit = min_crop_size - (cy2 - cy1)
        cy1 = max(0, cy1 - deficit // 2)
        cy2 = min(h, cy1 + min_crop_size)
        cy1 = max(0, cy2 - min_crop_size)

    crop_w = cx2 - cx1
    crop_h = cy2 - cy1
    if crop_w < min_crop_size or crop_h < min_crop_size:
        return image_rgb, boxes, False

    cropped_rgb = image_rgb[cy1:cy2, cx1:cx2]
    new_boxes: list[tuple[int, float, float, float, float]] = []
    for cid, cx, cy, bw, bh in boxes:
        bx1 = (cx - bw / 2.0) * w
        by1 = (cy - bh / 2.0) * h
        bx2 = (cx + bw / 2.0) * w
        by2 = (cy + bh / 2.0) * h

        ix1 = max(cx1, bx1) - cx1
        iy1 = max(cy1, by1) - cy1
        ix2 = min(cx2, bx2) - cx1
        iy2 = min(cy2, by2) - cy1
        nw = (ix2 - ix1) / crop_w
        nh = (iy2 - iy1) / crop_h
        if nw <= 0.12 or nh <= 0.12:
            continue
        ncx = ((ix1 + ix2) / 2.0) / crop_w
        ncy = ((iy1 + iy2) / 2.0) / crop_h
        new_boxes.append((cid, round(ncx, 6), round(ncy, 6), round(nw, 6), round(nh, 6)))

    if not new_boxes:
        return image_rgb, boxes, False
    return cropped_rgb, new_boxes, True


def clean_raw_dataset_quality(
    raw_dir: Path,
    min_sharpness: float = 55.0,
    isolate_small_boxes: bool = True,
    apply_changes: bool = False,
    rejected_dir: Path | None = None,
) -> dict[str, Any]:
    """Quét toàn bộ raw_dir để lọc bỏ ảnh mờ / lẫn vật thể khác và cô lập đối tượng nhỏ."""
    cfg = load_dataset_sources()
    rej_root = rejected_dir or (raw_dir.parent / "_rejected")

    kept_per_class: dict[str, int] = {}
    rejected_reasons: dict[str, int] = {}
    isolated_count = 0

    for cls in cfg.get("sources", []):
        slug = cls["slug"]
        cls_dir = raw_dir / slug
        if not cls_dir.exists():
            kept_per_class[cls["name_vi"]] = 0
            continue

        kept = 0
        for img_path in sorted(cls_dir.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTS:
                continue

            txt_path = img_path.with_suffix(".txt")
            boxes = parse_yolo_txt(txt_path)
            try:
                img_rgb = load_image_rgb(img_path)
            except Exception:
                rejected_reasons["corrupt_file"] = rejected_reasons.get("corrupt_file", 0) + 1
                if apply_changes:
                    img_path.unlink(missing_ok=True)
                    txt_path.unlink(missing_ok=True)
                continue

            # Nếu có nhãn bbox từ Open Images và đối tượng chính nhỏ trên nền rộng -> cô lập trước khi kiểm
            if isolate_small_boxes and boxes:
                cropped_rgb, new_boxes, did_crop = isolate_small_bbox_crop(img_rgb, boxes)
                if did_crop:
                    img_rgb = cropped_rgb
                    boxes = new_boxes
                    isolated_count += 1
                    if apply_changes:
                        Image.fromarray(img_rgb).save(img_path, format="JPEG", quality=92)
                        lines = [f"{c} {x:.6f} {y:.6f} {bw:.6f} {bh:.6f}" for c, x, y, bw, bh in boxes]
                        txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

            ok, reason, _ = evaluate_image_purity(
                img_rgb,
                boxes=boxes if boxes else None,
                min_sharpness=min_sharpness,
            )
            if not ok:
                rejected_reasons[reason] = rejected_reasons.get(reason, 0) + 1
                if apply_changes:
                    dest_rej = rej_root / reason / slug
                    dest_rej.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(img_path), str(dest_rej / img_path.name))
                    if txt_path.exists():
                        shutil.move(str(txt_path), str(dest_rej / txt_path.name))
                continue

            kept += 1

        kept_per_class[cls["name_vi"]] = kept

    return {
        "status": "success",
        "apply_changes": apply_changes,
        "min_sharpness": min_sharpness,
        "isolated_crops": isolated_count,
        "total_kept": sum(kept_per_class.values()),
        "total_rejected": sum(rejected_reasons.values()),
        "rejected_reasons": rejected_reasons,
        "kept_per_class": kept_per_class,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Lọc ảnh training rõ nét và không lẫn sang vật thể khác"
    )
    parser.add_argument("--raw-dir", type=Path, default=PROJECT_ROOT / "dataset" / "raw")
    parser.add_argument("--min-sharpness", type=float, default=55.0)
    parser.add_argument("--no-isolate", action="store_true")
    parser.add_argument("--apply", action="store_true", help="Thực sự di chuyển ảnh không đạt vào _rejected")
    args = parser.parse_args()

    res = clean_raw_dataset_quality(
        raw_dir=args.raw_dir,
        min_sharpness=args.min_sharpness,
        isolate_small_boxes=not args.no_isolate,
        apply_changes=args.apply,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
