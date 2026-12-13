"""Đóng gói bundle huấn luyện `colab_train_bundle_72vi.zip` để upload lên Google Colab GPU."""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SKIP_DIR_NAMES = {"__pycache__", ".venv", "outputs", "temp_uploads", "node_modules"}
SKIP_SUFFIXES = {".pyc", ".pyo"}


def build_colab_bundle(
    output_zip: Path,
    include_processed: bool = False,
    mode: str = "ingredients",
) -> dict[str, object]:
    """Đóng gói config, python-ai, dataset (nguyên liệu hoặc món ăn) vào file zip gọn nhẹ."""
    include_roots = [
        PROJECT_ROOT / "config",
        PROJECT_ROOT / "python-ai",
        PROJECT_ROOT / "models" / "pretrained",
    ]
    if mode in {"ingredients", "all"}:
        include_roots.append(PROJECT_ROOT / "dataset" / "raw")
        if include_processed and (PROJECT_ROOT / "dataset" / "processed").exists():
            include_roots.append(PROJECT_ROOT / "dataset" / "processed")
    if mode in {"dishes", "all"} and (PROJECT_ROOT / "dataset" / "dishes_raw").exists():
        include_roots.append(PROJECT_ROOT / "dataset" / "dishes_raw")

    file_count = 0
    raw_images = 0
    raw_txts = 0

    output_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for root in include_roots:
            if not root.exists():
                continue
            for path in sorted(root.rglob("*")):
                if not path.is_file():
                    continue
                if any(part in SKIP_DIR_NAMES for part in path.parts):
                    continue
                if path.suffix.lower() in SKIP_SUFFIXES:
                    continue
                if any(part.startswith(".tmp_") for part in path.parts):
                    continue

                arcname = path.relative_to(PROJECT_ROOT).as_posix()
                zf.write(path, arcname=arcname)
                file_count += 1
                if "dataset/raw/" in arcname:
                    if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
                        raw_images += 1
                    elif path.suffix.lower() == ".txt":
                        raw_txts += 1

    size_mb = round(output_zip.stat().st_size / (1024.0 * 1024.0), 2)
    return {
        "status": "success",
        "bundle_path": str(output_zip),
        "size_mb": size_mb,
        "total_files": file_count,
        "raw_images": raw_images,
        "raw_label_txts": raw_txts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Đóng gói bundle huấn luyện Colab")
    parser.add_argument(
        "--mode",
        choices=["ingredients", "dishes", "all"],
        default="ingredients",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
    )
    parser.add_argument("--include-processed", action="store_true")
    args = parser.parse_args()

    default_names = {
        "ingredients": "colab_train_bundle_74vi.zip",
        "dishes": "colab_train_bundle_dishes_81vi.zip",
        "all": "colab_train_bundle_all.zip",
    }
    output_path = args.output or (PROJECT_ROOT / default_names[args.mode])

    res = build_colab_bundle(
        output_zip=output_path,
        include_processed=args.include_processed,
        mode=args.mode,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
