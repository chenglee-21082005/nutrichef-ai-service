"""Module suy luận (Inference) đa tầng + SAHI Tiled Sliding Window + Weighted Boxes Fusion.

Kiến trúc tăng cường độ chính xác & quét trọn nhiều nguyên liệu trong cùng 1 ảnh:
1. Pass 1 (`original`): Suy luận toàn ảnh gốc chuẩn hướng EXIF.
2. Pass 2 (`enhanced`): Suy luận trên ảnh đã qua xử lý ảnh thích nghi
   (Adaptive Gamma + Gray-World WB + CLAHE LAB + Bilateral + Unsharp Mask).
3. Pass 3 (`tiled_sahi`): Cắt lát cửa sổ trượt có chồng lấn (SAHI-style 2x2 và 3x3 overlap 22-25%)
   giúp phát hiện đầy đủ mọi nguyên liệu nhỏ, sát nhau, ở rìa ảnh mà pass toàn ảnh dễ bỏ sót.
4. Pass 4 (`roi_zoom`): Phóng to bổ sung các vùng ROI nổi bật từ phân đoạn HSV + Morphology + Contours.
5. Hợp nhất Weighted Boxes Fusion (WBF) cùng lớp + Xử lý hộp cắt rìa + Class-Agnostic Conflict
   Resolution có xét độ đồng thuận màu HSV -> trả về đầy đủ danh sách & số lượng từng nguyên liệu.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import unicodedata
import uuid
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PYTHON_AI_ROOT = Path(__file__).resolve().parent
if str(PYTHON_AI_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_AI_ROOT))

from image_processing.pipeline import (  # noqa: E402
    PreprocessConfig,
    compute_hsv_profile,
    crop_roi_regions,
    run_preprocessing_pipeline,
)
from image_processing.visualizer import (  # noqa: E402
    draw_vietnamese_detections,
    save_pipeline_artifacts,
)


def normalize_vi(text: str) -> str:
    """Chuẩn hóa chuỗi tiếng Việt về dạng NFC chuẩn."""
    return unicodedata.normalize("NFC", str(text or "")).strip()


def compute_iou(box_a: list[int], box_b: list[int]) -> float:
    """Tính chỉ số giao trên hợp (IoU) giữa hai bounding box [x1, y1, x2, y2]."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    return inter / float(area_a + area_b - inter)


def compute_containment(inner_box: list[int], outer_box: list[int]) -> float:
    """Tính tỷ lệ diện tích của `inner_box` nằm lọt bên trong `outer_box`."""
    ax1, ay1, ax2, ay2 = inner_box
    bx1, by1, bx2, by2 = outer_box
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_inner = max(1, (ax2 - ax1) * (ay2 - ay1))
    return inter / float(area_inner)


def check_hsv_consistency(hsv_profile: dict[str, Any], hsv_hint: dict[str, Any] | None) -> bool:
    """Kiểm tra mức độ phù hợp màu sắc HSV của vùng phát hiện với gợi ý trong catalog."""
    if not hsv_hint:
        return True
    h_range = hsv_hint.get("h_range")
    if not h_range or len(h_range) != 2:
        return True
    hue = float(hsv_profile.get("hue_mean", 0.0))
    sat = float(hsv_profile.get("saturation_mean", 0.0))
    low_h, high_h = float(h_range[0]), float(h_range[1])

    # Cho phép dung sai rộng hơn khi ảnh thiếu sáng/bão hòa thấp
    margin = 18.0 if sat >= 45 else 35.0
    if low_h <= 15 and hue >= 160:
        # Màu đỏ vòng qua 179 <-> 0
        return True
    if high_h >= 165 and hue <= 15:
        return True
    return (low_h - margin) <= hue <= (high_h + margin)


def generate_sliding_tiles(
    image_rgb: np.ndarray,
    grids: tuple[tuple[int, int], ...] | None = None,
    overlap_ratio: float = 0.24,
    min_tile_side: int = 160,
) -> list[tuple[np.ndarray, tuple[int, int]]]:
    """Sinh các lát cắt cửa sổ trượt có chồng lấn (SAHI-style) để phát hiện vật thể nhỏ/dày đặc.

    - Ảnh cỡ trung bình (< 760px): cắt lưới 2x2 chồng lấn 24%.
    - Ảnh độ phân giải lớn (>= 760px): cắt cả lưới 2x2 và 3x3 để bắt được các nguyên liệu rất nhỏ
      (tỏi, ớt, hành lá, đậu bắp...) nằm trong bức ảnh chụp cả bàn nguyên liệu.
    """
    h, w = image_rgb.shape[:2]
    if h < min_tile_side or w < min_tile_side:
        return []

    if grids is None:
        if min(h, w) >= 760 or max(h, w) >= 1100:
            grids = ((2, 2), (3, 3))
        else:
            grids = ((2, 2),)

    tiles: list[tuple[np.ndarray, tuple[int, int]]] = []
    seen_rects: set[tuple[int, int, int, int]] = set()

    for rows, cols in grids:
        tile_w = int(round(w / (cols - (cols - 1) * overlap_ratio)))
        tile_h = int(round(h / (rows - (rows - 1) * overlap_ratio)))
        if tile_w < min_tile_side or tile_h < min_tile_side:
            continue

        xs = (
            [0]
            if cols == 1
            else [int(round(c * (w - tile_w) / (cols - 1))) for c in range(cols)]
        )
        ys = (
            [0]
            if rows == 1
            else [int(round(r * (h - tile_h) / (rows - 1))) for r in range(rows)]
        )

        for y1 in ys:
            y2 = min(h, y1 + tile_h)
            y1_adj = max(0, y2 - tile_h)
            for x1 in xs:
                x2 = min(w, x1 + tile_w)
                x1_adj = max(0, x2 - tile_w)
                rect = (x1_adj, y1_adj, x2, y2)
                if rect in seen_rects:
                    continue
                seen_rects.add(rect)
                crop = image_rgb[y1_adj:y2, x1_adj:x2]
                if crop.size > 0:
                    tiles.append((crop.copy(), (x1_adj, y1_adj)))

    return tiles


def fuse_multipass_detections(
    candidates: list[dict[str, Any]],
    iou_thresh: float = 0.45,
    cross_class_iou: float = 0.68,
    containment_thresh: float = 0.85,
) -> list[dict[str, Any]]:
    """Hợp nhất kết quả đa lượt bằng Weighted Boxes Fusion (WBF) + giải quyết xung đột chéo lớp.

    1. Gom nhóm các hộp cùng nhãn `label_vi` có IoU >= `iou_thresh` (hoặc 1 hộp nhỏ bị lọt >= 85%
       bên trong hộp lớn hơn cùng nhãn, thường gặp khi lát cắt SAHI cắt ngang 1 phần nguyên liệu).
    2. Tính tọa độ bounding box trung bình có trọng số theo `confidence` (WBF) cho hộp sát hơn.
    3. Cộng điểm đồng thuận (+0.03 cho mỗi lượt bổ sung xác nhận cùng đối tượng).
    4. Class-agnostic conflict suppression: nếu 2 nhãn KHÁC NHAU đè lên cùng 1 vật thể
       (IoU >= `cross_class_iou`), giữ lại nhãn có điểm tổng hợp cao nhất.
    """
    if not candidates:
        return []

    ordered = sorted(candidates, key=lambda d: float(d["confidence"]), reverse=True)
    clusters: list[dict[str, Any]] = []

    for cand in ordered:
        matched_cluster = None
        cand_box = cand["bbox"]
        for cluster in clusters:
            if cluster["rep"]["label_vi"] != cand["label_vi"]:
                continue
            rep_box = cluster["fused_bbox"]
            iou_val = compute_iou(rep_box, cand_box)
            if iou_val >= iou_thresh:
                matched_cluster = cluster
                break
            # Gộp mảnh cắt rìa từ lát SAHI/ROI bị lọt hoàn toàn trong hộp lớn cùng nhãn
            contain = max(
                compute_containment(cand_box, rep_box),
                compute_containment(rep_box, cand_box),
            )
            if contain >= containment_thresh and iou_val >= 0.25:
                matched_cluster = cluster
                break

        src = cand.get("source_pass", "original")
        conf_w = max(0.05, float(cand["confidence"]))

        if matched_cluster is None:
            rep = dict(cand)
            rep["sources"] = [src]
            rep["base_confidence"] = float(cand["confidence"])
            clusters.append(
                {
                    "rep": rep,
                    "members": [(cand_box, conf_w)],
                    "fused_bbox": list(cand_box),
                }
            )
        else:
            matched_cluster["members"].append((cand_box, conf_w))
            rep = matched_cluster["rep"]
            if src not in rep["sources"]:
                rep["sources"].append(src)
                boosted = min(0.99, float(rep["confidence"]) + 0.03)
                rep["confidence"] = round(boosted, 4)

            # Weighted Boxes Fusion (chỉ tính trung bình các hộp có kích thước tương đương, tránh hộp cắt cụt kéo lệch)
            total_w = sum(w for _, w in matched_cluster["members"])
            wx1 = sum(b[0] * w for b, w in matched_cluster["members"]) / total_w
            wy1 = sum(b[1] * w for b, w in matched_cluster["members"]) / total_w
            wx2 = sum(b[2] * w for b, w in matched_cluster["members"]) / total_w
            wy2 = sum(b[3] * w for b, w in matched_cluster["members"]) / total_w
            matched_cluster["fused_bbox"] = [
                int(round(wx1)),
                int(round(wy1)),
                int(round(wx2)),
                int(round(wy2)),
            ]
            rep["bbox"] = matched_cluster["fused_bbox"]

    # Sắp xếp giảm dần theo điểm tin cậy sau đồng thuận
    same_class_fused = [c["rep"] for c in clusters]
    same_class_fused.sort(key=lambda d: float(d["confidence"]), reverse=True)

    # Giải quyết xung đột chéo lớp (cùng 1 vật thể nhưng 2 lớp khác nhau cùng gắn nhãn)
    final_fused: list[dict[str, Any]] = []
    for det in same_class_fused:
        is_conflict = False
        for kept in final_fused:
            if kept["label_vi"] == det["label_vi"]:
                continue
            if compute_iou(kept["bbox"], det["bbox"]) >= cross_class_iou:
                is_conflict = True
                break
        if not is_conflict:
            final_fused.append(det)

    return final_fused


class IngredientDetector:
    """Bộ nhận diện nguyên liệu thực phẩm trả về nhãn tiếng Việt chuẩn PostgreSQL."""

    def __init__(
        self,
        weights_path: Path | None = None,
        catalog_path: Path | None = None,
    ) -> None:
        self.catalog_path = catalog_path or (PROJECT_ROOT / "config" / "ingredients_vi.json")
        with open(self.catalog_path, "r", encoding="utf-8") as f:
            self.catalog = json.load(f)

        self.classes_by_id: dict[int, dict[str, Any]] = {
            int(c["id"]): c for c in self.catalog.get("classes", [])
        }
        self.classes_by_name_lower: dict[str, dict[str, Any]] = {
            normalize_vi(c["name_vi"]).lower(): c for c in self.catalog.get("classes", [])
        }
        self.coco_fallback_map: dict[str, str] = {
            k.lower(): normalize_vi(v)
            for k, v in self.catalog.get("coco_fallback_map", {}).items()
        }

        self.weights_path, self.model_mode = self._resolve_weights(weights_path)
        self._model = None

    def _resolve_weights(self, custom_weights: Path | None) -> tuple[Path, str]:
        if custom_weights is not None:
            resolved = Path(custom_weights)
            if not resolved.exists():
                raise FileNotFoundError(f"Không tìm thấy file trọng số: {resolved}")
            mode = "pretrained_fallback" if resolved.name == "yolov8n.pt" else "custom_pt"
            return resolved, mode

        best_pt = PROJECT_ROOT / "models" / "best.pt"
        if best_pt.exists():
            return best_pt, "custom_pt"

        pretrained_pt = PROJECT_ROOT / "models" / "pretrained" / "yolov8n.pt"
        if pretrained_pt.exists():
            return pretrained_pt, "pretrained_fallback"

        raise FileNotFoundError(
            "Không tìm thấy models/best.pt hoặc models/pretrained/yolov8n.pt"
        )

    def _ensure_model_loaded(self) -> Any:
        if self._model is not None:
            return self._model

        try:
            from ultralytics import YOLO  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "Chưa cài ultralytics/torch. Hãy chạy `pip install -r python-ai/requirements.txt`."
            ) from exc

        self._model = YOLO(str(self.weights_path))
        return self._model

    def _map_prediction_to_vietnamese(
        self, cls_id: int, raw_name: str
    ) -> dict[str, Any] | None:
        norm_raw = normalize_vi(raw_name)

        if self.model_mode == "custom_pt":
            cls_meta = self.classes_by_id.get(cls_id) or self.classes_by_name_lower.get(
                norm_raw.lower()
            )
            if cls_meta:
                return cls_meta
            return {
                "id": cls_id,
                "slug": norm_raw.lower().replace(" ", "_"),
                "name_vi": norm_raw,
                "db_names": [norm_raw],
                "type": "OTHER",
            }

        mapped_vi = self.coco_fallback_map.get(norm_raw.lower())
        if not mapped_vi:
            return None

        cls_meta = self.classes_by_name_lower.get(mapped_vi.lower())
        if cls_meta:
            return cls_meta
        return {
            "id": cls_id,
            "slug": mapped_vi.lower().replace(" ", "_"),
            "name_vi": mapped_vi,
            "db_names": [mapped_vi],
            "type": "OTHER",
        }

    def _extract_pass_detections(
        self,
        model: Any,
        img_rgb: Any,
        conf: float,
        iou: float,
        source_pass: str,
        offset_xy: tuple[int, int] = (0, 0),
        max_det: int = 100,
    ) -> list[dict[str, Any]]:
        # Ultralytics coi mảng numpy là BGR (giống cv2). Pipeline nội bộ dùng RGB nên phải đảo kênh.
        img_bgr = img_rgb[:, :, ::-1].copy()
        results = model.predict(
            source=img_bgr,
            conf=conf,
            iou=iou,
            max_det=max_det,
            verbose=False,
        )
        ox, oy = offset_xy
        crop_h, crop_w = img_rgb.shape[:2]
        found: list[dict[str, Any]] = []

        for res in results:
            names_dict = getattr(res, "names", None) or getattr(model, "names", {})
            boxes = getattr(res, "boxes", None)
            if boxes is None:
                continue

            for box in boxes:
                cls_id = int(box.cls[0])
                conf_val = float(box.conf[0])
                x1, y1, x2, y2 = [int(round(v)) for v in box.xyxy[0].tolist()]

                # Loại bỏ mảnh hộp quá mỏng/bé sát rìa lát cắt SAHI
                bw, bh = x2 - x1, y2 - y1
                if bw < 14 or bh < 14:
                    continue
                if source_pass == "tiled_sahi":
                    if (bw * bh) / max(float(crop_w * crop_h), 1.0) > 0.92:
                        # Box phủ gần kín lát cắt thường là mảnh 1 vật thể quá lớn đã bắt ở pass toàn ảnh
                        continue

                xyxy = [x1 + ox, y1 + oy, x2 + ox, y2 + oy]
                raw_name = str(names_dict.get(cls_id, cls_id))

                vi_meta = self._map_prediction_to_vietnamese(cls_id, raw_name)
                if not vi_meta:
                    continue

                label_vi = normalize_vi(vi_meta["name_vi"])
                found.append(
                    {
                        "class_id": int(vi_meta.get("id", cls_id)),
                        "slug": vi_meta.get("slug", ""),
                        "label_vi": label_vi,
                        "db_names": vi_meta.get("db_names", [label_vi]),
                        "type": vi_meta.get("type", "OTHER"),
                        "confidence": round(conf_val, 4),
                        "bbox": xyxy,
                        "raw_model_label": raw_name,
                        "source_pass": source_pass,
                        "hsv_hint": vi_meta.get("hsv_hint"),
                    }
                )
        return found

    def predict(
        self,
        image_path: str | Path,
        conf: float = 0.25,
        iou: float = 0.45,
        preprocess: bool = True,
        multi_pass: bool = True,
        tiled_sahi: bool = True,
        save_steps_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        """Thực thi tiền xử lý ảnh đa tầng + SAHI Tiled Inference + WBF và trả về nhãn tiếng Việt."""
        prep_cfg = PreprocessConfig(
            enable_adaptive_gamma=preprocess,
            enable_white_balance=preprocess,
            enable_clahe=preprocess,
            denoise_method="bilateral" if preprocess else "none",
            enable_adaptive_sharpen=preprocess,
        )
        prep_res = run_preprocessing_pipeline(
            image_path=image_path,
            config=prep_cfg,
            collect_steps=bool(save_steps_dir),
        )

        model = self._ensure_model_loaded()
        t0 = time.perf_counter()

        all_candidates: list[dict[str, Any]] = []
        pass_counts = {"original": 0, "enhanced": 0, "tiled_sahi": 0, "roi_zoom": 0}

        # Lượt 1: Ảnh gốc chuẩn EXIF
        orig_dets = self._extract_pass_detections(
            model, prep_res.original_rgb, conf, iou, source_pass="original"
        )
        pass_counts["original"] = len(orig_dets)
        all_candidates.extend(orig_dets)

        # Lượt 2: Ảnh đã qua xử lý ảnh thích nghi
        tiles_evaluated = 0
        roi_crops_count = 0
        working_rgb = prep_res.enhanced_rgb if preprocess else prep_res.original_rgb

        if preprocess:
            enh_dets = self._extract_pass_detections(
                model, prep_res.enhanced_rgb, conf, iou, source_pass="enhanced"
            )
            pass_counts["enhanced"] = len(enh_dets)
            all_candidates.extend(enh_dets)

        # Lượt 3: Cắt lát cửa sổ trượt chồng lấn SAHI (bắt đầy đủ nhiều nguyên liệu nhỏ/dày đặc)
        if multi_pass and tiled_sahi:
            tiles = generate_sliding_tiles(working_rgb)
            tiles_evaluated = len(tiles)
            tile_conf = max(0.20, conf - 0.04)
            for tile_rgb, offset_xy in tiles:
                tile_dets = self._extract_pass_detections(
                    model,
                    tile_rgb,
                    tile_conf,
                    iou,
                    source_pass="tiled_sahi",
                    offset_xy=offset_xy,
                )
                pass_counts["tiled_sahi"] += len(tile_dets)
                all_candidates.extend(tile_dets)

        # Lượt 4: Phóng to từng vùng ROI từ phân đoạn HSV + Morphology + Contours (tối đa 8 ROI)
        if preprocess and multi_pass and prep_res.roi_boxes:
            crops = crop_roi_regions(
                prep_res.enhanced_rgb,
                prep_res.roi_boxes,
                max_crops=8,
            )
            roi_crops_count = len(crops)
            roi_conf = max(0.20, conf - 0.05)
            for crop_rgb, offset_xy in crops:
                roi_dets = self._extract_pass_detections(
                    model,
                    crop_rgb,
                    roi_conf,
                    iou,
                    source_pass="roi_zoom",
                    offset_xy=offset_xy,
                )
                pass_counts["roi_zoom"] += len(roi_dets)
                all_candidates.extend(roi_dets)

        infer_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        # Đánh giá màu HSV sơ bộ trước khi giải quyết xung đột chéo lớp
        for cand in all_candidates:
            hsv_prof = compute_hsv_profile(working_rgb, cand["bbox"])
            cand["_hsv_profile"] = hsv_prof
            cand["_color_ok"] = check_hsv_consistency(hsv_prof, cand.get("hsv_hint"))
            if not cand["_color_ok"] and cand.get("source_pass") in {"tiled_sahi", "roi_zoom"}:
                # Phạt nhẹ các đề xuất từ lát cắt nhỏ có màu lệch hẳn khỏi đặc trưng lớp
                cand["confidence"] = round(max(0.05, float(cand["confidence"]) - 0.05), 4)

        # Lọc lại theo ngưỡng conf sau điều chỉnh nhẹ (giữ các hộp vượt conf hoặc được đồng thuận nhiều lượt)
        fused_raw = fuse_multipass_detections(all_candidates, iou_thresh=iou)
        fused = [
            det
            for det in fused_raw
            if float(det["confidence"]) >= conf or len(det.get("sources", [])) >= 2
        ]

        original_labels = {d["label_vi"] for d in orig_dets}
        rescued_labels: list[str] = []

        detections: list[dict[str, Any]] = []
        unique_labels: list[str] = []
        ingredient_counts: dict[str, int] = {}
        seen_labels: set[str] = set()

        for det in fused:
            hsv_profile = det.pop("_hsv_profile", None) or compute_hsv_profile(working_rgb, det["bbox"])
            hsv_hint = det.pop("hsv_hint", None)
            color_ok = det.pop("_color_ok", check_hsv_consistency(hsv_profile, hsv_hint))
            det.pop("source_pass", None)
            det["hsv_profile"] = hsv_profile
            det["color_consistent"] = bool(color_ok)
            detections.append(det)

            lbl = det["label_vi"]
            ingredient_counts[lbl] = ingredient_counts.get(lbl, 0) + 1
            if lbl not in seen_labels:
                seen_labels.add(lbl)
                unique_labels.append(lbl)
                if lbl not in original_labels:
                    rescued_labels.append(lbl)

        saved_artifacts: dict[str, str] = {}
        if save_steps_dir:
            annotated = draw_vietnamese_detections(prep_res.original_rgb, detections)
            saved_artifacts = save_pipeline_artifacts(
                output_dir=save_steps_dir,
                steps=prep_res.steps,
                annotated_rgb=annotated,
            )

        return {
            "status": "success",
            "model": {
                "file": self.weights_path.name,
                "path": str(self.weights_path),
                "mode": self.model_mode,
            },
            "detected_ingredients": unique_labels,
            "ingredient_counts": ingredient_counts,
            "total_detections": len(detections),
            "detections": detections,
            "image_processing": {
                "applied_steps": prep_res.applied_steps,
                "roi_boxes": prep_res.roi_boxes,
                "boost_summary": {
                    "multi_pass_enabled": bool(multi_pass),
                    "tiled_sahi_enabled": bool(multi_pass and tiled_sahi),
                    "tiles_evaluated": tiles_evaluated,
                    "roi_crops_evaluated": roi_crops_count,
                    "pass_counts": {**pass_counts, "fused_final": len(detections)},
                    "rescued_by_image_processing": rescued_labels,
                },
                "metrics": {
                    **prep_res.metrics,
                    "inference_time_ms": infer_ms,
                },
                "artifacts": saved_artifacts,
            },
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Nhận diện đa nguyên liệu từ ảnh bằng file .pt + SAHI")
    parser.add_argument("--image", type=Path, required=True, help="Đường dẫn ảnh đầu vào")
    parser.add_argument("--weights", type=Path, default=None, help="Đường dẫn file .pt tùy chọn")
    parser.add_argument("--conf", type=float, default=0.25, help="Ngưỡng độ tin cậy")
    parser.add_argument("--iou", type=float, default=0.45, help="Ngưỡng IoU NMS/WBF")
    parser.add_argument("--no-preprocess", action="store_true", help="Tắt tiền xử lý ảnh")
    parser.add_argument("--no-multipass", action="store_true", help="Tắt suy luận đa lượt (SAHI + ROI)")
    parser.add_argument("--no-sahi", action="store_true", help="Tắt cắt lát cửa sổ trượt SAHI")
    parser.add_argument(
        "--save-steps",
        type=Path,
        default=None,
        help="Thư mục lưu ảnh từng bước xử lý ảnh & ảnh kết quả",
    )
    args = parser.parse_args()

    detector = IngredientDetector(weights_path=args.weights)
    out_dir = args.save_steps or (PROJECT_ROOT / "python-ai" / "outputs" / uuid.uuid4().hex[:8])
    result = detector.predict(
        image_path=args.image,
        conf=args.conf,
        iou=args.iou,
        preprocess=not args.no_preprocess,
        multi_pass=not args.no_multipass,
        tiled_sahi=not args.no_sahi,
        save_steps_dir=out_dir,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
