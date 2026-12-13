"""Chuẩn bị dataset YOLOv8 nguyên liệu tiếng Việt từ dữ liệu thô hoặc YOLO sẵn có.

Hỗ trợ 2 chế độ:
1. Folder theo từng nguyên liệu (`dataset/raw/<slug hoặc tên tiếng Việt>/*.jpg`):
   Sử dụng pipeline Xử lý ảnh (HSV + Morphology + Contour ROI) để tự động sinh
   bounding box YOLO ban đầu (`--auto-label`) nếu ảnh chưa có file `.txt`.
2. Dataset đã có sẵn ảnh + nhãn YOLO `.txt`:
   Chuẩn hóa, kiểm tra hợp lệ class_id (0..38), chia tập train/val/test và xuất `dataset.yaml`.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PYTHON_AI_ROOT = PROJECT_ROOT / "python-ai"
if str(PYTHON_AI_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_AI_ROOT))

from data_prep.auto_label_boxes import detect_tight_boxes_cv  # noqa: E402
from image_processing.pipeline import (  # noqa: E402
    extract_roi_contours,
    load_image_rgb,
    segment_foreground_hsv,
)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def normalize_lookup(text: str) -> str:
    """Chuẩn hóa chuỗi tiếng Việt để đối chiếu slug/tên nguyên liệu."""
    nfc = unicodedata.normalize("NFC", str(text or "")).strip().lower()
    nfd = unicodedata.normalize("NFD", nfc)
    no_accent = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
    no_accent = no_accent.replace("đ", "d")
    cleaned = "".join(ch if ch.isalnum() else "_" for ch in no_accent)
    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")
    return cleaned.strip("_")


def load_label_catalog(config_path: Path | None = None) -> dict[str, Any]:
    """Đọc danh mục lớp nguyên liệu tiếng Việt từ config/ingredients_vi.json."""
    cfg_path = config_path or (PROJECT_ROOT / "config" / "ingredients_vi.json")
    with open(cfg_path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_alias_to_class_id(catalog: dict[str, Any]) -> dict[str, int]:
    """Tạo bảng tra nhanh từ thư mục/alias/slug sang class_id chuẩn (ưu tiên khớp đúng slug trước)."""
    mapping: dict[str, int] = {}
    classes = catalog.get("classes", [])
    # Ưu tiên ánh xạ chính xác slug của tất cả các lớp trước để tránh alias bỏ dấu đè lên slug lớp khác (vd: 'bò' vs 'bo')
    for cls in classes:
        cid = int(cls["id"])
        slug_key = normalize_lookup(cls.get("slug", ""))
        if slug_key:
            mapping[slug_key] = cid

    for cls in classes:
        cid = int(cls["id"])
        candidates = [
            cls.get("name_vi", ""),
            *cls.get("db_names", []),
            *cls.get("aliases", []),
        ]
        for cand in candidates:
            key = normalize_lookup(cand)
            if key and key not in mapping:
                mapping[key] = cid
    return mapping


def bbox_xyxy_to_yolo(bbox: list[int], width: int, height: int) -> tuple[float, float, float, float]:
    """Chuyển bounding box [x1, y1, x2, y2] sang chuẩn YOLO (cx, cy, w, h) thuộc [0, 1]."""
    x1, y1, x2, y2 = bbox
    bw = max(1.0, float(x2 - x1))
    bh = max(1.0, float(y2 - y1))
    cx = (x1 + x2) / (2.0 * max(width, 1))
    cy = (y1 + y2) / (2.0 * max(height, 1))
    nw = bw / max(width, 1)
    nh = bh / max(height, 1)
    return (
        round(min(max(cx, 0.0), 1.0), 6),
        round(min(max(cy, 0.0), 1.0), 6),
        round(min(max(nw, 0.01), 1.0), 6),
        round(min(max(nh, 0.01), 1.0), 6),
    )


def auto_detect_primary_yolo_boxes(image_path: Path, class_id: int, max_boxes: int = 4) -> list[str]:
    """Dùng GrabCut + HSV + Morphology + Contours để tự tạo nhãn YOLO bám sát vật thể."""
    img_rgb = load_image_rgb(image_path)
    h, w = img_rgb.shape[:2]
    rois = detect_tight_boxes_cv(img_rgb, max_boxes=max_boxes, min_area_ratio=0.025)

    if not rois:
        cx, cy, bw, bh = 0.5, 0.5, 0.84, 0.84
        return [f"{class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"]

    lines: list[str] = []
    for box in rois:
        cx, cy, bw, bh = bbox_xyxy_to_yolo(box, w, h)
        lines.append(f"{class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    return lines


def validate_yolo_label_lines(label_path: Path, num_classes: int) -> list[str]:
    """Đọc và lọc các dòng nhãn YOLO hợp lệ."""
    valid_lines: list[str] = []
    if not label_path.exists():
        return valid_lines

    with open(label_path, "r", encoding="utf-8") as f:
        for raw_line in f:
            parts = raw_line.strip().split()
            if len(parts) != 5:
                continue
            try:
                cid = int(float(parts[0]))
                cx, cy, bw, bh = [float(x) for x in parts[1:]]
            except ValueError:
                continue
            if not (0 <= cid < num_classes):
                continue
            if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
                continue
            valid_lines.append(f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    return valid_lines


def write_dataset_yaml(output_dir: Path, catalog: dict[str, Any]) -> Path:
    """Sinh file dataset.yaml trỏ tới output_dir với nhãn tiếng Việt."""
    yaml_path = output_dir / "dataset.yaml"
    classes = sorted(catalog["classes"], key=lambda item: int(item["id"]))
    lines = [
        f"path: {output_dir.resolve().as_posix()}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "",
        f"nc: {len(classes)}",
        "",
        "names:",
    ]
    for cls in classes:
        lines.append(f"  {int(cls['id'])}: {cls['name_vi']}")

    yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return yaml_path


def prepare_dataset(
    raw_dir: Path,
    output_dir: Path,
    train_ratio: float = 0.7,
    val_ratio: float = 0.2,
    auto_label: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Chuẩn bị dataset YOLOv8 chia train/val/test và xuất file cấu hình YAML."""
    catalog = load_label_catalog()
    num_classes = len(catalog["classes"])
    alias_map = build_alias_to_class_id(catalog)

    samples: list[tuple[Path, list[str], int]] = []
    skipped_dirs: list[str] = []

    if not raw_dir.exists():
        raise FileNotFoundError(f"Không tìm thấy thư mục dữ liệu thô: {raw_dir}")

    for entry in sorted(raw_dir.iterdir()):
        if not entry.is_dir():
            continue
        key = normalize_lookup(entry.name)
        if key not in alias_map:
            skipped_dirs.append(entry.name)
            continue
        cid = alias_map[key]

        for img_path in sorted(entry.rglob("*")):
            if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTS:
                continue

            txt_path = img_path.with_suffix(".txt")
            label_lines = validate_yolo_label_lines(txt_path, num_classes)
            if not label_lines and auto_label:
                label_lines = auto_detect_primary_yolo_boxes(img_path, cid)

            if label_lines:
                samples.append((img_path, label_lines, cid))

    if not samples:
        raise RuntimeError(
            "Không tìm thấy ảnh hợp lệ nào trong thư mục raw_dir. "
            "Hãy tạo thư mục con theo tên nguyên liệu (vd: ca_chua/, trung/, thit_ga_uc/)."
        )

    rng = random.Random(seed)
    by_class: dict[int, list[tuple[Path, list[str], int]]] = {}
    for sample in samples:
        by_class.setdefault(sample[2], []).append(sample)

    splits: dict[str, list[tuple[Path, list[str], int]]] = {
        "train": [],
        "val": [],
        "test": [],
    }

    # Chia tập phân tầng (stratified split) theo từng lớp để lớp nào cũng có mặt ở train/val/test
    for cid_items in by_class.values():
        rng.shuffle(cid_items)
        n = len(cid_items)
        if n == 1:
            splits["train"].append(cid_items[0])
            continue
        if n == 2:
            splits["train"].append(cid_items[0])
            splits["val"].append(cid_items[1])
            continue

        t_end = max(1, int(round(n * train_ratio)))
        v_end = min(n - 1, t_end + max(1, int(round(n * val_ratio))))
        if t_end >= v_end:
            t_end = max(1, n - 2)
            v_end = n - 1

        splits["train"].extend(cid_items[:t_end])
        splits["val"].extend(cid_items[t_end:v_end])
        splits["test"].extend(cid_items[v_end:])

    total = len(samples)

    for split_name in ("train", "val", "test"):
        img_split_dir = output_dir / "images" / split_name
        lbl_split_dir = output_dir / "labels" / split_name
        if img_split_dir.exists():
            shutil.rmtree(img_split_dir)
        if lbl_split_dir.exists():
            shutil.rmtree(lbl_split_dir)
        img_split_dir.mkdir(parents=True, exist_ok=True)
        lbl_split_dir.mkdir(parents=True, exist_ok=True)

    counts = {}
    class_hist: dict[str, int] = {}
    id_to_name = {int(c["id"]): c["name_vi"] for c in catalog["classes"]}

    for split_name, items in splits.items():
        counts[split_name] = len(items)
        for idx, (img_path, label_lines, cid) in enumerate(items, start=1):
            cls_name = id_to_name.get(cid, str(cid))
            class_hist[cls_name] = class_hist.get(cls_name, 0) + 1
            stem = f"{cid:02d}_{split_name}_{idx:05d}"
            dest_img = output_dir / "images" / split_name / f"{stem}{img_path.suffix.lower()}"
            dest_lbl = output_dir / "labels" / split_name / f"{stem}.txt"
            shutil.copy2(img_path, dest_img)
            dest_lbl.write_text("\n".join(label_lines) + "\n", encoding="utf-8")

    yaml_path = write_dataset_yaml(output_dir, catalog)
    summary = {
        "total_samples": total,
        "splits": counts,
        "classes_detected": class_hist,
        "skipped_dirs": skipped_dirs,
        "dataset_yaml": str(yaml_path),
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Chuẩn bị dataset YOLOv8 nguyên liệu tiếng Việt")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=PROJECT_ROOT / "dataset" / "raw",
        help="Thư mục chứa ảnh nguyên liệu theo từng thư mục lớp",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "dataset" / "processed",
        help="Thư mục đầu ra chuẩn YOLO (images/ và labels/)",
    )
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--no-auto-label", action="store_true", help="Tắt tự động gán nhãn ROI")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    summary = prepare_dataset(
        raw_dir=args.raw_dir,
        output_dir=args.output_dir,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        auto_label=not args.no_auto_label,
        seed=args.seed,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
