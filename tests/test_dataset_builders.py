"""Unit tests cho hệ thống tải, import, kiểm toán và chuẩn hóa dataset 39 nguyên liệu tiếng Việt."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PYTHON_AI_ROOT = PROJECT_ROOT / "python-ai"
if str(PYTHON_AI_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_AI_ROOT))

from data_prep.dataset_audit import audit_raw_dataset  # noqa: E402
from data_prep.dataset_common import (  # noqa: E402
    build_external_alias_map,
    load_dataset_sources,
    validate_and_save_image_bytes,
)
from data_prep.dataset_quality import (  # noqa: E402
    clean_raw_dataset_quality,
    evaluate_image_purity,
    is_clean_title_or_url,
    isolate_small_bbox_crop,
)
from data_prep.fetch_openimages import (  # noqa: E402
    build_mid_to_target_class,
    collect_boxes_from_csv,
    parse_class_descriptions,
)
from data_prep.import_yolo_dataset import import_external_yolo_dataset  # noqa: E402
from data_prep.prepare_dataset import load_label_catalog, prepare_dataset  # noqa: E402


def _make_jpeg_bytes(color: tuple[int, int, int], size: tuple[int, int] = (300, 300)) -> bytes:
    img = Image.new("RGB", size, (240, 240, 240))
    draw = ImageDraw.Draw(img)
    draw.ellipse([60, 60, size[0] - 60, size[1] - 60], fill=color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


class TestDatasetBuilders(unittest.TestCase):
    def test_dataset_sources_matches_ingredients_vi_1_to_1(self) -> None:
        catalog = load_label_catalog()
        sources = load_dataset_sources()
        self.assertEqual(len(catalog["classes"]), 72)
        self.assertEqual(len(sources["sources"]), 72)

        for cat_item, src_item in zip(catalog["classes"], sources["sources"]):
            self.assertEqual(cat_item["id"], src_item["id"])
            self.assertEqual(cat_item["slug"], src_item["slug"])
            self.assertEqual(cat_item["name_vi"], src_item["name_vi"])

        alias_map = build_external_alias_map(sources)
        self.assertEqual(alias_map["tomato"]["id"], 15)
        self.assertEqual(alias_map["water spinach"]["id"], 16)
        self.assertEqual(alias_map["lemongrass"]["id"], 32)
        self.assertEqual(alias_map["tofu"]["id"], 8)
        self.assertEqual(alias_map["bell pepper"]["id"], 39)
        self.assertEqual(alias_map["avocado"]["id"], 40)
        self.assertEqual(alias_map["dragon fruit"]["id"], 71)

    def test_openimages_csv_parsing_and_yolo_conversion(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            desc_csv = tmp_dir / "class-descriptions.csv"
            desc_csv.write_text(
                "/m/07j87,Tomato\n/m/0fj52s,Carrot\n/m/01g317,Person\n",
                encoding="utf-8",
            )
            bbox_csv = tmp_dir / "val-bbox.csv"
            bbox_csv.write_text(
                "ImageID,Source,LabelName,Confidence,XMin,XMax,YMin,YMax,IsOccluded,IsTruncated,IsGroupOf,IsDepiction,IsInside\n"
                "img001,xclick,/m/07j87,1,0.10,0.50,0.20,0.60,0,0,0,0,0\n"
                "img002,xclick,/m/07j87,1,0.10,0.50,0.20,0.60,0,0,1,0,0\n"
                "img003,xclick,/m/01g317,1,0.00,0.90,0.00,0.90,0,0,0,0,0\n",
                encoding="utf-8",
            )

            sources = load_dataset_sources()
            display_to_mid = parse_class_descriptions(desc_csv)
            mid_to_cls = build_mid_to_target_class(sources, display_to_mid)
            self.assertIn("/m/07j87", mid_to_cls)
            self.assertNotIn("/m/01g317", mid_to_cls)

            boxes = collect_boxes_from_csv(bbox_csv, mid_to_cls)
            self.assertIn("img001", boxes)
            self.assertNotIn("img002", boxes)  # IsGroupOf == 1 bị lọc
            self.assertNotIn("img003", boxes)  # Person không thuộc nguyên liệu
            cid, cx, cy, bw, bh = boxes["img001"][0]
            self.assertEqual(cid, 15)
            self.assertAlmostEqual(cx, 0.30, places=5)
            self.assertAlmostEqual(cy, 0.40, places=5)
            self.assertAlmostEqual(bw, 0.40, places=5)
            self.assertAlmostEqual(bh, 0.40, places=5)

    def test_import_external_yolo_zip_and_audit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            zip_path = tmp_dir / "roboflow_export.zip"
            raw_dir = tmp_dir / "raw"

            img_bytes_1 = _make_jpeg_bytes((220, 40, 40))
            img_bytes_2 = _make_jpeg_bytes((245, 240, 220))
            with zipfile.ZipFile(zip_path, "w") as zf:
                zf.writestr(
                    "data.yaml",
                    "names: ['tomato', 'chicken breast', 'tofu', 'dining_table']\n",
                )
                zf.writestr("train/images/a.jpg", img_bytes_1)
                zf.writestr("train/labels/a.txt", "0 0.5 0.5 0.4 0.4\n3 0.5 0.5 0.9 0.9\n")
                zf.writestr("train/images/b.jpg", img_bytes_2)
                zf.writestr("train/labels/b.txt", "2 0.4 0.6 0.3 0.3\n")

            res = import_external_yolo_dataset(zip_path, raw_dir)
            self.assertIn("Cà chua", res["imported_classes"])
            self.assertIn("Đậu phụ", res["imported_classes"])
            self.assertIn("dining_table", res["unmapped_external_classes"])

            tomato_txt = (raw_dir / "ca_chua" / "ext_ca_chua_00001.txt").read_text(encoding="utf-8")
            self.assertTrue(tomato_txt.startswith("15 0.5 0.5 0.4 0.4"))
            self.assertNotIn("dining_table", tomato_txt)

            # Kiểm thử audit: thêm 1 ảnh hỏng + 1 ảnh trùng lặp để test --fix
            ok, _, _ = validate_and_save_image_bytes(img_bytes_1, raw_dir / "ca_chua" / "dup.jpg")
            self.assertTrue(ok)
            (raw_dir / "ca_chua" / "corrupt.jpg").write_bytes(b"not_an_image")

            audit_res = audit_raw_dataset(raw_dir, min_per_class=1, fix=True)
            self.assertEqual(audit_res["removed_corrupt"], 1)
            self.assertEqual(audit_res["removed_duplicates"], 1)

    def test_stratified_split_covers_train_val_test(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            raw_dir = tmp_dir / "raw"
            out_dir = tmp_dir / "processed"
            for slug, color in [("ca_chua", (220, 40, 40)), ("tao", (180, 40, 50))]:
                d = raw_dir / slug
                d.mkdir(parents=True, exist_ok=True)
                img_bytes = _make_jpeg_bytes(color)
                for idx in range(5):
                    (d / f"{slug}_{idx}.jpg").write_bytes(img_bytes)

            summary = prepare_dataset(raw_dir=raw_dir, output_dir=out_dir, auto_label=True)
            self.assertGreaterEqual(summary["splits"]["train"], 6)
            self.assertGreaterEqual(summary["splits"]["val"], 2)
            self.assertGreaterEqual(summary["splits"]["test"], 2)

    def test_dataset_quality_filter_and_isolation(self) -> None:
        import numpy as np

        self.assertTrue(is_clean_title_or_url("File:Fresh_red_tomato_01.jpg"))
        self.assertFalse(is_clean_title_or_url("File:Tomato_soup_in_restaurant_bowl.jpg"))
        self.assertFalse(is_clean_title_or_url("File:Supermarket_produce_aisle.jpg"))

        # Ảnh phẳng đồng màu (mờ/không chi tiết) -> phải bị từ chối
        flat_img = np.full((300, 300, 3), 180, dtype=np.uint8)
        ok_flat, reason_flat, _ = evaluate_image_purity(flat_img, min_sharpness=55.0)
        self.assertFalse(ok_flat)
        self.assertEqual(reason_flat, "blurry_low_sharpness")

        # Ảnh sắc nét có 1 đối tượng rõ ràng ở góc trên nền rộng -> isolate crop tách gọn đối tượng
        sharp_scene = np.full((600, 800, 3), 235, dtype=np.uint8)
        sharp_scene[180:330, 300:460] = [215, 40, 35]
        sharp_scene[210:300, 330:430:2] = [245, 90, 85]  # tạo kết cấu sắc nét
        ok_sharp, reason_sharp, _ = evaluate_image_purity(
            sharp_scene, boxes=[(15, 0.475, 0.425, 0.2, 0.25)], min_sharpness=55.0
        )
        self.assertTrue(ok_sharp, reason_sharp)

        cropped, new_boxes, did_crop = isolate_small_bbox_crop(
            sharp_scene, [(15, 0.475, 0.425, 0.2, 0.25)]
        )
        self.assertTrue(did_crop)
        self.assertLess(cropped.shape[0], 600)
        self.assertGreater(new_boxes[0][3], 0.5)

        with tempfile.TemporaryDirectory() as tmp:
            raw_dir = Path(tmp) / "raw"
            (raw_dir / "ca_chua").mkdir(parents=True, exist_ok=True)
            Image.fromarray(flat_img).save(raw_dir / "ca_chua" / "blurry.jpg", format="JPEG")
            Image.fromarray(sharp_scene).save(raw_dir / "ca_chua" / "clean.jpg", format="JPEG")
            (raw_dir / "ca_chua" / "clean.txt").write_text("15 0.475 0.425 0.2 0.25\n", encoding="utf-8")

            report = clean_raw_dataset_quality(raw_dir, min_sharpness=55.0, apply_changes=True)
            self.assertEqual(report["kept_per_class"]["Cà chua"], 1)
            self.assertEqual(report["total_rejected"], 1)
            self.assertEqual(report["isolated_crops"], 1)


if __name__ == "__main__":
    unittest.main()
