"""Tải ảnh và bounding box thật từ Open Images V6/V7 (Google Cloud Storage + AWS S3)
và ánh xạ trực tiếp sang nhãn tiếng Việt chuẩn của Data.sql.

Không cần API key. Mặc định đọc các split `validation` và `test` (nhẹ, tải nhanh)
và hỗ trợ thêm `train` khi chạy trên Google Colab (`--splits validation test train`).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

PYTHON_AI_ROOT = Path(__file__).resolve().parents[1]
if str(PYTHON_AI_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_AI_ROOT))

from data_prep.dataset_common import (  # noqa: E402
    DEFAULT_USER_AGENT,
    PROJECT_ROOT,
    collect_existing_hashes,
    count_class_images,
    load_dataset_sources,
    validate_and_save_image_bytes,
)

CLASS_DESC_URLS = [
    "https://storage.googleapis.com/openimages/v6/oidv6-class-descriptions.boxable.csv",
    "https://storage.googleapis.com/openimages/2018_04/class-descriptions-boxable.csv",
]

SPLIT_BBOX_CSV_URLS: dict[str, list[str]] = {
    "validation": [
        "https://storage.googleapis.com/openimages/2018_04/validation/validation-annotations-bbox.csv",
        "https://storage.googleapis.com/openimages/validation/validation-annotations-bbox.csv",
    ],
    "test": [
        "https://storage.googleapis.com/openimages/2018_04/test/test-annotations-bbox.csv",
        "https://storage.googleapis.com/openimages/test/test-annotations-bbox.csv",
    ],
    "train": [
        "https://storage.googleapis.com/openimages/v6/oidv6-train-annotations-bbox.csv",
        "https://storage.googleapis.com/openimages/2018_04/train/train-annotations-bbox.csv",
    ],
}


def download_first_available(urls: list[str], dest: Path) -> Path:
    """Tải file từ danh sách URL dự phòng và lưu vào cache cục bộ."""
    if dest.exists() and dest.stat().st_size > 1024:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    last_err: Exception | None = None
    for url in urls:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": DEFAULT_USER_AGENT})
            with urllib.request.urlopen(req, timeout=60) as resp, open(dest, "wb") as out_f:
                while True:
                    chunk = resp.read(1024 * 256)
                    if not chunk:
                        break
                    out_f.write(chunk)
            return dest
        except Exception as exc:
            last_err = exc
            if dest.exists():
                dest.unlink(missing_ok=True)
    raise RuntimeError(f"Không tải được metadata từ {urls}: {last_err}")


def parse_class_descriptions(csv_path: Path) -> dict[str, str]:
    """Đọc bảng ánh xạ DisplayName.lower() -> LabelName (/m/...)."""
    display_to_mid: dict[str, str] = {}
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) < 2:
                continue
            mid, display = row[0].strip(), row[1].strip()
            if mid == "LabelName":
                continue
            display_to_mid[display.lower()] = mid
    return display_to_mid


def build_mid_to_target_class(
    sources_cfg: dict[str, Any],
    display_to_mid: dict[str, str],
) -> dict[str, dict[str, Any]]:
    """Ánh xạ Open Images LabelName (/m/...) -> lớp tiếng Việt trong dataset_sources.json."""
    mid_to_cls: dict[str, dict[str, Any]] = {}
    for cls in sources_cfg.get("sources", []):
        for oi_name in cls.get("openimages_classes", []):
            mid = display_to_mid.get(oi_name.strip().lower())
            if mid:
                mid_to_cls[mid] = cls
    return mid_to_cls


def collect_boxes_from_csv(
    bbox_csv: Path,
    mid_to_cls: dict[str, dict[str, Any]],
    max_candidates_per_class: int = 120,
) -> dict[str, list[tuple[int, float, float, float, float]]]:
    """Đọc từng dòng file CSV annotation (tiết kiệm RAM) và gom box chuẩn YOLO theo ImageID."""
    image_boxes: dict[str, list[tuple[int, float, float, float, float]]] = defaultdict(list)
    class_image_sets: dict[int, set[str]] = defaultdict(set)
    target_mids = set(mid_to_cls.keys())

    with open(bbox_csv, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            mid = row.get("LabelName", "").strip()
            if mid not in target_mids:
                continue
            if (
                row.get("IsGroupOf") == "1"
                or row.get("IsDepiction") == "1"
                or row.get("IsOccluded") == "1"
                or row.get("IsTruncated") == "1"
            ):
                continue

            cls_info = mid_to_cls[mid]
            cid = int(cls_info["id"])
            img_id = row.get("ImageID", "").strip()
            if not img_id:
                continue

            if (
                img_id not in class_image_sets[cid]
                and len(class_image_sets[cid]) >= max_candidates_per_class
            ):
                continue

            try:
                xmin = float(row["XMin"])
                xmax = float(row["XMax"])
                ymin = float(row["YMin"])
                ymax = float(row["YMax"])
            except (KeyError, ValueError):
                continue

            bw = xmax - xmin
            bh = ymax - ymin
            if bw <= 0.03 or bh <= 0.03:
                continue

            cx = (xmin + xmax) / 2.0
            cy = (ymin + ymax) / 2.0
            image_boxes[img_id].append((cid, cx, cy, bw, bh))
            class_image_sets[cid].add(img_id)

    return image_boxes


def _download_one_openimage(
    split: str,
    image_id: str,
    boxes: list[tuple[int, float, float, float, float]],
    primary_slug: str,
    raw_dir: Path,
    min_size: int = 200,
) -> tuple[bool, str]:
    url = f"https://open-images-dataset.s3.amazonaws.com/{split}/{image_id}.jpg"
    dest_dir = raw_dir / primary_slug
    dest_img = dest_dir / f"oi_{split}_{image_id}.jpg"
    dest_txt = dest_dir / f"oi_{split}_{image_id}.txt"

    if dest_img.exists() and dest_txt.exists():
        return True, "already_exists"

    try:
        req = urllib.request.Request(url, headers={"User-Agent": DEFAULT_USER_AGENT})
        with urllib.request.urlopen(req, timeout=20) as resp:
            raw_bytes = resp.read()
    except Exception as exc:
        return False, f"http_error:{exc}"

    ok, reason_or_md5, _ = validate_and_save_image_bytes(raw_bytes, dest_img, min_size=min_size)
    if not ok:
        return False, reason_or_md5

    lines = [
        f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"
        for cid, cx, cy, bw, bh in boxes
    ]
    dest_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return True, reason_or_md5


def fetch_openimages(
    raw_dir: Path,
    cache_dir: Path,
    target_per_class: int = 70,
    splits: tuple[str, ...] = ("validation", "test"),
    workers: int = 8,
) -> dict[str, Any]:
    """Tải ảnh và nhãn bounding box từ Open Images vào raw_dir/<slug>/."""
    sources_cfg = load_dataset_sources()
    id_to_slug = {int(c["id"]): c["slug"] for c in sources_cfg["sources"]}
    id_to_name = {int(c["id"]): c["name_vi"] for c in sources_cfg["sources"]}

    desc_csv = download_first_available(
        CLASS_DESC_URLS,
        cache_dir / "oidv6-class-descriptions-boxable.csv",
    )
    display_to_mid = parse_class_descriptions(desc_csv)
    mid_to_cls = build_mid_to_target_class(sources_cfg, display_to_mid)

    downloaded_counts: dict[str, int] = defaultdict(int)
    for cid, slug in id_to_slug.items():
        if any(c["id"] == cid and c.get("openimages_classes") for c in sources_cfg["sources"]):
            downloaded_counts[id_to_name[cid]] = count_class_images(raw_dir, slug)

    for split in splits:
        if split not in SPLIT_BBOX_CSV_URLS:
            continue

        # Bỏ qua tải CSV của split tiếp theo nếu mọi lớp Open Images đã đủ ảnh
        openimages_cids = {int(c["id"]) for c in sources_cfg["sources"] if c.get("openimages_classes")}
        if all(count_class_images(raw_dir, id_to_slug[cid]) >= target_per_class for cid in openimages_cids):
            break

        bbox_csv = download_first_available(
            SPLIT_BBOX_CSV_URLS[split],
            cache_dir / f"{split}-annotations-bbox.csv",
        )
        image_boxes = collect_boxes_from_csv(
            bbox_csv,
            mid_to_cls,
            max_candidates_per_class=max(target_per_class * 2, 120),
        )

        # Kiểm tra trước hash hiện có để hạn chế tải trùng
        existing_by_slug = {
            slug: collect_existing_hashes(raw_dir / slug)[0]
            for slug in id_to_slug.values()
        }

        tasks: list[tuple[str, list[tuple[int, float, float, float, float]], str, int]] = []
        planned_per_cid: dict[int, int] = {
            int(c["id"]): count_class_images(raw_dir, c["slug"])
            for c in sources_cfg["sources"]
        }

        for img_id, boxes in image_boxes.items():
            primary_cid = boxes[0][0]
            if planned_per_cid.get(primary_cid, 0) >= target_per_class:
                continue
            slug = id_to_slug[primary_cid]
            if (raw_dir / slug / f"oi_{split}_{img_id}.jpg").exists():
                continue
            tasks.append((img_id, boxes, slug, primary_cid))
            planned_per_cid[primary_cid] = planned_per_cid.get(primary_cid, 0) + 1

        with ThreadPoolExecutor(max_workers=workers) as pool:
            future_map = {
                pool.submit(_download_one_openimage, split, img_id, boxes, slug, raw_dir): (slug, cid)
                for img_id, boxes, slug, cid in tasks
            }
            for fut in as_completed(future_map):
                slug, cid = future_map[fut]
                ok, info = fut.result()
                if ok and info not in {"already_exists"}:
                    if info in existing_by_slug.get(slug, set()):
                        continue
                    existing_by_slug.setdefault(slug, set()).add(info)
                    downloaded_counts[id_to_name[cid]] = count_class_images(raw_dir, slug)

    return {
        "status": "success",
        "splits": list(splits),
        "classes_with_openimages": dict(downloaded_counts),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Tải dữ liệu Open Images ánh xạ sang 39 nhãn tiếng Việt")
    parser.add_argument("--raw-dir", type=Path, default=PROJECT_ROOT / "dataset" / "raw")
    parser.add_argument("--cache-dir", type=Path, default=PROJECT_ROOT / "dataset" / "_cache_openimages")
    parser.add_argument("--target-per-class", type=int, default=70)
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["validation", "test"],
        choices=["validation", "test", "train"],
    )
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    res = fetch_openimages(
        raw_dir=args.raw_dir,
        cache_dir=args.cache_dir,
        target_per_class=args.target_per_class,
        splits=tuple(args.splits),
        workers=args.workers,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
