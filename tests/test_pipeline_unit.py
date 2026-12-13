"""Unit tests cho pipeline Xử lý ảnh, chuẩn bị dữ liệu, augmentation và ánh xạ nhãn tiếng Việt."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PYTHON_AI_ROOT = PROJECT_ROOT / "python-ai"
if str(PYTHON_AI_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_AI_ROOT))

from data_prep.augment_dataset import (  # noqa: E402
    augment_training_split,
    flip_horizontal,
    flip_vertical,
    rotate_90_cw,
)
from data_prep.auto_label_boxes import (  # noqa: E402
    detect_tight_boxes_cv,
    extract_foreground_rgba,
)
from data_prep.generate_multi_ingredient_scenes import (  # noqa: E402
    generate_multi_ingredient_for_split,
)
from data_prep.prepare_dataset import (  # noqa: E402
    load_label_catalog,
    normalize_lookup,
    prepare_dataset,
)
from image_processing.pipeline import (  # noqa: E402
    PreprocessConfig,
    adaptive_gamma_correction,
    analyze_contours_and_convex_hull,
    apply_clahe_lab,
    apply_histogram_equalization,
    assess_image_quality,
    compare_edge_and_threshold_operators,
    compute_histogram_cdf,
    compute_hsv_profile,
    crop_roi_regions,
    denoise_image,
    detect_edges_canny,
    extract_roi_contours,
    gray_world_white_balance,
    letterbox_resize,
    run_preprocessing_pipeline,
    segment_foreground_hsv,
    unsharp_mask_sharpen,
)
from image_processing.visualizer import (  # noqa: E402
    draw_contours_and_convex_hull,
    draw_vietnamese_detections,
    render_edge_comparison_grid,
    render_histogram_cdf_comparison,
    save_pipeline_artifacts,
)
from inference import (  # noqa: E402
    IngredientDetector,
    check_hsv_consistency,
    fuse_multipass_detections,
    generate_sliding_tiles,
)


def _make_sample_image(path: Path, color: tuple[int, int, int] = (220, 45, 40)) -> None:
    arr = np.full((320, 480, 3), 235, dtype=np.uint8)
    img = Image.fromarray(arr)
    draw = ImageDraw.Draw(img)
    draw.ellipse([140, 70, 340, 250], fill=color, outline=(50, 50, 50), width=2)
    img.save(path, format="JPEG", quality=92)


class TestImageProcessingAndDataset(unittest.TestCase):
    def test_preprocessing_pipeline_and_visualization(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            img_path = tmp_dir / "tomato.jpg"
            _make_sample_image(img_path, color=(225, 40, 35))

            res = run_preprocessing_pipeline(img_path, PreprocessConfig(), collect_steps=True)
            self.assertEqual(res.original_rgb.shape, (320, 480, 3))
            self.assertEqual(res.enhanced_rgb.shape, (320, 480, 3))
            self.assertIn("gray_world_white_balance", res.applied_steps)
            self.assertIn("clahe_lab", res.applied_steps)
            self.assertGreaterEqual(len(res.roi_boxes), 1)

            profile = compute_hsv_profile(res.enhanced_rgb, res.roi_boxes[0])
            self.assertEqual(profile["dominant_color_vi"], "Đỏ")

            resized, scale, pad = letterbox_resize(res.enhanced_rgb, (640, 640))
            self.assertEqual(resized.shape, (640, 640, 3))
            self.assertGreater(scale, 1.0)
            self.assertEqual(len(pad), 2)

            wb = gray_world_white_balance(res.original_rgb)
            clahe = apply_clahe_lab(wb)
            den = denoise_image(clahe, "bilateral")
            edges = detect_edges_canny(den)
            mask = segment_foreground_hsv(den)
            rois = extract_roi_contours(mask)
            self.assertEqual(edges.shape, (320, 480))
            self.assertGreaterEqual(len(rois), 1)

            annotated = draw_vietnamese_detections(
                res.original_rgb,
                [
                    {
                        "label_vi": "Cà chua",
                        "confidence": 0.94,
                        "bbox": res.roi_boxes[0],
                        "type": "VEGETABLE",
                    }
                ],
            )
            saved = save_pipeline_artifacts(tmp_dir / "out", res.steps, annotated)
            self.assertIn("08_detection_result", saved)
            self.assertIn("montage", saved)
            for fname in saved.values():
                self.assertTrue((tmp_dir / "out" / fname).exists())

    def test_prepare_and_augment_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            raw_dir = tmp_dir / "raw"
            out_dir = tmp_dir / "processed"

            for folder, color in [
                ("ca_chua", (220, 40, 35)),
                ("Cà rốt", (240, 120, 20)),
                ("dua_chuot", (45, 150, 60)),
            ]:
                d = raw_dir / folder
                d.mkdir(parents=True, exist_ok=True)
                for idx in range(4):
                    _make_sample_image(d / f"img_{idx}.jpg", color=color)

            summary = prepare_dataset(raw_dir=raw_dir, output_dir=out_dir, auto_label=True, seed=7)
            self.assertEqual(summary["total_samples"], 12)
            self.assertTrue((out_dir / "dataset.yaml").exists())
            yaml_text = (out_dir / "dataset.yaml").read_text(encoding="utf-8")
            self.assertIn("nc: 72", yaml_text)
            self.assertIn("15: Cà chua", yaml_text)
            self.assertIn("0: Thịt gà ức", yaml_text)
            self.assertIn("39: Ớt chuông", yaml_text)
            self.assertIn("71: Thanh long", yaml_text)

            multi_summary = generate_multi_ingredient_for_split(
                out_dir, split="train", num_scenes=4, canvas_size=(480, 480), seed=11
            )
            self.assertEqual(multi_summary["created"], 4)
            self.assertGreaterEqual(multi_summary["total_boxes"], 8)

            aug_summary = augment_training_split(out_dir)
            self.assertGreater(aug_summary["augmented_created"], 0)

    def test_augmentation_bbox_math(self) -> None:
        img = np.zeros((100, 200, 3), dtype=np.uint8)
        boxes = [(15, 0.25, 0.4, 0.2, 0.3)]

        _, h_boxes = flip_horizontal(img, boxes)
        self.assertAlmostEqual(h_boxes[0][1], 0.75, places=6)
        self.assertAlmostEqual(h_boxes[0][2], 0.4, places=6)

        _, v_boxes = flip_vertical(img, boxes)
        self.assertAlmostEqual(v_boxes[0][1], 0.25, places=6)
        self.assertAlmostEqual(v_boxes[0][2], 0.6, places=6)

        rot_img, r_boxes = rotate_90_cw(img, boxes)
        self.assertEqual(rot_img.shape, (200, 100, 3))
        self.assertAlmostEqual(r_boxes[0][1], 0.6, places=6)
        self.assertAlmostEqual(r_boxes[0][2], 0.25, places=6)
        self.assertAlmostEqual(r_boxes[0][3], 0.3, places=6)
        self.assertAlmostEqual(r_boxes[0][4], 0.2, places=6)

    def test_vietnamese_catalog_and_detector_mapping(self) -> None:
        catalog = load_label_catalog()
        self.assertEqual(len(catalog["classes"]), 72)
        self.assertEqual(normalize_lookup("Thịt gà ức"), "thit_ga_uc")
        self.assertEqual(normalize_lookup("Đậu phụ"), "dau_phu")
        self.assertEqual(normalize_lookup("Ớt chuông"), "ot_chuong")

        # Khởi tạo detector ở chế độ fallback yolov8n.pt tường minh
        fallback_pt = PROJECT_ROOT / "models" / "pretrained" / "yolov8n.pt"
        detector = IngredientDetector(weights_path=fallback_pt)
        self.assertEqual(detector.weights_path.name, "yolov8n.pt")
        self.assertEqual(detector.model_mode, "pretrained_fallback")

        mapped_apple = detector._map_prediction_to_vietnamese(47, "apple")
        self.assertIsNotNone(mapped_apple)
        self.assertEqual(mapped_apple["name_vi"], "Táo")

        mapped_person = detector._map_prediction_to_vietnamese(0, "person")
        self.assertIsNone(mapped_person)

        # Kiểm thử ánh xạ ở chế độ custom_pt
        detector.model_mode = "custom_pt"
        mapped_vi = detector._map_prediction_to_vietnamese(8, "Đậu phụ")
        self.assertIsNotNone(mapped_vi)
        self.assertEqual(mapped_vi["name_vi"], "Đậu phụ")

    def test_adaptive_enhancement_roi_crop_and_multipass_fusion(self) -> None:
        # Ảnh tối thiếu sáng -> adaptive gamma phải kích hoạt < 1.0 và làm tăng độ sáng
        dark_img = np.full((320, 480, 3), 50, dtype=np.uint8)
        dark_img[90:230, 160:320] = [120, 30, 25]
        q_dark = assess_image_quality(dark_img)
        self.assertLess(q_dark["brightness_mean"], 95.0)
        gamma_img, gamma_val = adaptive_gamma_correction(dark_img, q_dark["brightness_mean"])
        self.assertLess(gamma_val, 1.0)
        self.assertGreater(float(gamma_img.mean()), float(dark_img.mean()))

        sharp = unsharp_mask_sharpen(gamma_img, amount=0.5)
        self.assertEqual(sharp.shape, dark_img.shape)

        # Cắt ROI nhỏ/vừa và bỏ qua box quá to phủ >72% ảnh
        crops = crop_roi_regions(dark_img, [[0, 0, 470, 310], [160, 90, 320, 230]])
        self.assertEqual(len(crops), 1)
        crop_arr, (ox, oy) = crops[0]
        self.assertGreater(crop_arr.shape[0], 140)
        self.assertLess(ox, 160)
        self.assertLess(oy, 90)

        # Hợp nhất đa lượt: 2 lượt cùng bắt Cà chua (IoU cao -> tăng consensus),
        # lượt roi_zoom cứu thêm Tỏi bị ảnh gốc bỏ sót
        fused = fuse_multipass_detections(
            [
                {
                    "label_vi": "Cà chua",
                    "confidence": 0.72,
                    "bbox": [100, 80, 260, 220],
                    "source_pass": "original",
                },
                {
                    "label_vi": "Cà chua",
                    "confidence": 0.78,
                    "bbox": [102, 82, 258, 218],
                    "source_pass": "enhanced",
                },
                {
                    "label_vi": "Tỏi",
                    "confidence": 0.61,
                    "bbox": [310, 180, 380, 240],
                    "source_pass": "roi_zoom",
                },
            ],
            iou_thresh=0.45,
        )
        self.assertEqual(len(fused), 2)
        self.assertEqual(fused[0]["label_vi"], "Cà chua")
        self.assertGreater(fused[0]["confidence"], 0.78)
        self.assertEqual(sorted(fused[0]["sources"]), ["enhanced", "original"])
        self.assertEqual(fused[1]["label_vi"], "Tỏi")
        self.assertEqual(fused[1]["sources"], ["roi_zoom"])

        self.assertTrue(
            check_hsv_consistency(
                {"hue_mean": 4.0, "saturation_mean": 180.0},
                {"h_range": [0, 10]},
            )
        )

        # Kiểm thử SAHI sliding tiles cho ảnh độ phân giải lớn (2x2 + 3x3 = 13 lát)
        large_img = np.full((900, 1200, 3), 220, dtype=np.uint8)
        tiles = generate_sliding_tiles(large_img)
        self.assertEqual(len(tiles), 13)

        # Kiểm thử xung đột chéo lớp (2 nhãn khác nhau đè lên cùng 1 hộp -> giữ nhãn confidence cao hơn)
        conflict_fused = fuse_multipass_detections(
            [
                {
                    "label_vi": "Thịt bò nạc",
                    "confidence": 0.84,
                    "bbox": [50, 50, 200, 200],
                    "source_pass": "original",
                },
                {
                    "label_vi": "Thịt heo ba chỉ",
                    "confidence": 0.52,
                    "bbox": [52, 52, 198, 198],
                    "source_pass": "tiled_sahi",
                },
            ],
            iou_thresh=0.45,
        )
        self.assertEqual(len(conflict_fused), 1)
        self.assertEqual(conflict_fused[0]["label_vi"], "Thịt bò nạc")

        # Kiểm thử tight bbox GrabCut/HSV + tách nền RGBA + vẽ nhiều nhãn chống đè
        sample_rgb = np.full((320, 480, 3), 240, dtype=np.uint8)
        sample_rgb[80:240, 150:330] = [215, 40, 35]
        tight_boxes = detect_tight_boxes_cv(sample_rgb)
        self.assertGreaterEqual(len(tight_boxes), 1)
        rgba = extract_foreground_rgba(sample_rgb, tight_boxes[0])
        self.assertEqual(rgba.shape[2], 4)

        dense_dets = [
            {
                "label_vi": f"Nguyên liệu {i}",
                "confidence": 0.85,
                "bbox": [20 + (i % 4) * 105, 20 + (i // 4) * 95, 110 + (i % 4) * 105, 100 + (i // 4) * 95],
                "type": "VEGETABLE",
            }
            for i in range(10)
        ]
        dense_vis = draw_vietnamese_detections(sample_rgb, dense_dets)
        self.assertEqual(dense_vis.shape, sample_rgb.shape)

    def test_academic_chapters_3_4_5_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            img_path = tmp_dir / "sample_ingredient.jpg"
            _make_sample_image(img_path, color=(210, 60, 40))

            res = run_preprocessing_pipeline(img_path, PreprocessConfig(), collect_steps=True)

            # Chương 3: Histogram + CDF & cân bằng toàn cục
            hist_before = compute_histogram_cdf(res.original_rgb)
            hist_after = compute_histogram_cdf(res.enhanced_rgb)
            self.assertEqual(len(hist_before["histogram"]), 256)
            self.assertEqual(len(hist_before["cdf_normalized"]), 256)
            self.assertAlmostEqual(hist_before["cdf_normalized"][-1], 1.0, places=4)
            he_img = apply_histogram_equalization(res.original_rgb)
            self.assertEqual(he_img.shape, res.original_rgb.shape)
            ch3_img = render_histogram_cdf_comparison(
                res.original_rgb, res.enhanced_rgb, hist_before, hist_after
            )
            self.assertEqual(ch3_img.ndim, 3)

            # Chương 4: So sánh Prewitt / Sobel / Scharr / Laplacian / Canny + Otsu
            edge_maps, edge_metrics = compare_edge_and_threshold_operators(res.enhanced_rgb)
            for key in ("prewitt", "sobel", "scharr", "laplacian", "canny", "otsu"):
                self.assertIn(key, edge_maps)
                self.assertEqual(edge_maps[key].shape, res.enhanced_rgb.shape)
            self.assertIn("otsu_threshold", edge_metrics)
            ch4_img = render_edge_comparison_grid(edge_maps, edge_metrics)
            self.assertEqual(ch4_img.ndim, 3)

            # Chương 5: Contour + Convex Hull + Area / Perimeter / Solidity
            mask = segment_foreground_hsv(res.enhanced_rgb)
            ch5_items = analyze_contours_and_convex_hull(mask, include_geometry=True)
            self.assertGreaterEqual(len(ch5_items), 1)
            first = ch5_items[0]
            self.assertGreater(first["area_px"], 0)
            self.assertGreater(first["perimeter_px"], 0)
            self.assertGreaterEqual(first["hull_area_px"], first["area_px"])
            self.assertGreater(first["solidity"], 0.5)
            ch5_img = draw_contours_and_convex_hull(res.enhanced_rgb, ch5_items)
            self.assertEqual(ch5_img.ndim, 3)

            # Kiểm tra pipeline tự xuất cả 3 ảnh báo cáo Chương 3-4-5
            saved = save_pipeline_artifacts(tmp_dir / "report_out", res.steps)
            for key in ("09_ch3_histogram_cdf", "10_ch4_edges_otsu", "11_ch5_contour_convex_hull"):
                self.assertIn(key, saved)
                self.assertTrue((tmp_dir / "report_out" / saved[key]).exists())


if __name__ == "__main__":
    unittest.main()
