"""Kiểm toán chất lượng, dọn ảnh lỗi/trùng lặp và cân bằng số lượng ảnh cho cả 39 lớp."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from PIL import Image

PYTHON_AI_ROOT = Path(__file__).resolve().parents[1]
if str(PYTHON_AI_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_AI_ROOT))

from data_prep.dataset_common import (  # noqa: E402
    IMAGE_EXTS,
    PROJECT_ROOT,
    compute_dhash,
    load_dataset_sources,
)


def audit_raw_dataset(
    raw_dir: Path,
    min_per_class: int = 50,
    max_per_class: int | None = None,
    fix: bool = False,
    min_resolution: int = 160,
) -> dict[str, Any]:
    """Kiểm tra từng lớp nguyên liệu trong raw_dir: số ảnh, ảnh có bbox sẵn, ảnh hỏng/trùng."""
    cfg = load_dataset_sources()
    per_class: list[dict[str, Any]] = []
    removed_corrupt = 0
    removed_duplicates = 0
    removed_excess = 0

    for cls in cfg.get("sources", []):
        slug = cls["slug"]
        cls_dir = raw_dir / slug
        if not cls_dir.exists():
            per_class.append(
                {
                    "id": cls["id"],
                    "slug": slug,
                    "name_vi": cls["name_vi"],
                    "images": 0,
                    "annotated_txt": 0,
                    "ready": False,
                }
            )
            continue

        seen_md5: set[str] = set()
        seen_dhash: set[str] = set()
        valid_files: list[Path] = []

        for img_path in sorted(cls_dir.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTS:
                continue

            is_corrupt = False
            is_dup = False
            try:
                raw_bytes = img_path.read_bytes()
                md5 = hashlib.md5(raw_bytes).hexdigest()
                with Image.open(img_path) as img:
                    img.verify()
                with Image.open(img_path) as img2:
                    w, h = img2.size
                    if w < min_resolution or h < min_resolution:
                        is_corrupt = True
                    else:
                        dhash = compute_dhash(img2)
                        if md5 in seen_md5 or dhash in seen_dhash:
                            is_dup = True
                        else:
                            seen_md5.add(md5)
                            seen_dhash.add(dhash)
            except Exception:
                is_corrupt = True

            if is_corrupt:
                removed_corrupt += 1
                if fix:
                    img_path.unlink(missing_ok=True)
                    img_path.with_suffix(".txt").unlink(missing_ok=True)
                continue

            if is_dup:
                removed_duplicates += 1
                if fix:
                    img_path.unlink(missing_ok=True)
                    img_path.with_suffix(".txt").unlink(missing_ok=True)
                continue

            valid_files.append(img_path)

        if fix and max_per_class and len(valid_files) > max_per_class:
            # Ưu tiên giữ lại ảnh có sẵn nhãn .txt (Open Images / Roboflow) trước khi cắt bớt
            valid_files.sort(key=lambda p: (0 if p.with_suffix(".txt").exists() else 1, p.name))
            for extra in valid_files[max_per_class:]:
                extra.unlink(missing_ok=True)
                extra.with_suffix(".txt").unlink(missing_ok=True)
                removed_excess += 1
            valid_files = valid_files[:max_per_class]

        txt_count = sum(1 for p in valid_files if p.with_suffix(".txt").exists())
        per_class.append(
            {
                "id": cls["id"],
                "slug": slug,
                "name_vi": cls["name_vi"],
                "images": len(valid_files),
                "annotated_txt": txt_count,
                "ready": len(valid_files) >= min_per_class,
            }
        )

    underrepresented = [item["name_vi"] for item in per_class if not item["ready"]]
    total_images = sum(item["images"] for item in per_class)
    total_annotated = sum(item["annotated_txt"] for item in per_class)

    return {
        "total_classes": len(per_class),
        "ready_classes": len(per_class) - len(underrepresented),
        "total_images": total_images,
        "total_preannotated_txt": total_annotated,
        "removed_corrupt": removed_corrupt,
        "removed_duplicates": removed_duplicates,
        "removed_excess": removed_excess,
        "underrepresented_classes": underrepresented,
        "classes": per_class,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Kiểm toán & làm sạch dataset nguyên liệu 39 lớp")
    parser.add_argument("--raw-dir", type=Path, default=PROJECT_ROOT / "dataset" / "raw")
    parser.add_argument("--min-per-class", type=int, default=50)
    parser.add_argument("--max-per-class", type=int, default=None)
    parser.add_argument("--fix", action="store_true", help="Xóa ảnh lỗi, trùng lặp hoặc vượt ngưỡng")
    args = parser.parse_args()

    summary = audit_raw_dataset(
        raw_dir=args.raw_dir,
        min_per_class=args.min_per_class,
        max_per_class=args.max_per_class,
        fix=args.fix,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
