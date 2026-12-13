"""Import và chuẩn hóa dataset YOLO có sẵn từ Roboflow Universe / Kaggle về 39 nhãn tiếng Việt."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import zipfile
from pathlib import Path
from typing import Any

try:
    import yaml  # type: ignore
except ImportError:
    yaml = None  # type: ignore

PYTHON_AI_ROOT = Path(__file__).resolve().parents[1]
if str(PYTHON_AI_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_AI_ROOT))

from data_prep.dataset_common import (  # noqa: E402
    IMAGE_EXTS,
    PROJECT_ROOT,
    build_external_alias_map,
    normalize_alias_key,
)


def _parse_yaml_names(data_yaml_path: Path) -> dict[int, str]:
    raw_text = data_yaml_path.read_text(encoding="utf-8")
    if yaml is not None:
        cfg = yaml.safe_load(raw_text) or {}
        names = cfg.get("names", {})
        if isinstance(names, list):
            return {idx: str(name) for idx, name in enumerate(names)}
        if isinstance(names, dict):
            return {int(k): str(v) for k, v in names.items()}
        return {}

    # Fallback thuần Python cho format names: ['a', 'b'] hoặc block key: value
    result: dict[int, str] = {}
    in_names = False
    for line in raw_text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("names:"):
            inline = stripped[len("names:") :].strip()
            if inline.startswith("[") and inline.endswith("]"):
                items = [x.strip().strip("'\"") for x in inline[1:-1].split(",") if x.strip()]
                return {idx: item for idx, item in enumerate(items)}
            in_names = True
            continue
        if in_names:
            if not line.startswith((" ", "\t", "-")):
                break
            if stripped.startswith("- "):
                result[len(result)] = stripped[2:].strip().strip("'\"")
            elif ":" in stripped:
                k_part, v_part = stripped.split(":", 1)
                if k_part.strip().isdigit():
                    result[int(k_part.strip())] = v_part.strip().strip("'\"")
    return result


def import_external_yolo_dataset(
    source_path: Path,
    raw_dir: Path,
    max_per_class: int = 200,
) -> dict[str, Any]:
    """Đọc thư mục hoặc file .zip chuẩn YOLO (có data.yaml) và gộp vào raw_dir/<slug>/."""
    extract_dir: Path | None = None
    dataset_root = source_path

    if source_path.is_file() and source_path.suffix.lower() == ".zip":
        extract_dir = raw_dir.parent / "_tmp_import_zip"
        if extract_dir.exists():
            shutil.rmtree(extract_dir)
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(source_path, "r") as zf:
            zf.extractall(extract_dir)
        dataset_root = extract_dir

    try:
        yaml_candidates = sorted(dataset_root.rglob("data.yaml"))
        if not yaml_candidates:
            raise FileNotFoundError(f"Không tìm thấy data.yaml trong {source_path}")
        data_yaml = yaml_candidates[0]
        ext_names = _parse_yaml_names(data_yaml)

        alias_map = build_external_alias_map()
        ext_id_to_target: dict[int, dict[str, Any]] = {}
        unmapped_names: list[str] = []

        for ext_id, ext_name in ext_names.items():
            key = normalize_alias_key(ext_name)
            matched = alias_map.get(key)
            if matched:
                ext_id_to_target[ext_id] = matched
            else:
                unmapped_names.append(ext_name)

        imported_counts: dict[str, int] = {}
        root_dir = data_yaml.parent

        for img_path in sorted(root_dir.rglob("*")):
            if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTS:
                continue

            # Tìm file nhãn .txt tương ứng trong YOLO layout (images/... -> labels/...)
            lbl_path = img_path.with_suffix(".txt")
            if not lbl_path.exists():
                parts = list(img_path.parts)
                if "images" in parts:
                    idx = len(parts) - 1 - parts[::-1].index("images")
                    parts[idx] = "labels"
                    lbl_path = Path(*parts).with_suffix(".txt")
            if not lbl_path.exists():
                continue

            remapped_lines: list[str] = []
            primary_target: dict[str, Any] | None = None
            for line in lbl_path.read_text(encoding="utf-8").splitlines():
                tokens = line.strip().split()
                if len(tokens) != 5:
                    continue
                try:
                    ext_cid = int(float(tokens[0]))
                except ValueError:
                    continue
                target_cls = ext_id_to_target.get(ext_cid)
                if not target_cls:
                    continue
                if primary_target is None:
                    primary_target = target_cls
                remapped_lines.append(f"{int(target_cls['id'])} {' '.join(tokens[1:])}")

            if not remapped_lines or primary_target is None:
                continue

            slug = primary_target["slug"]
            if imported_counts.get(primary_target["name_vi"], 0) >= max_per_class:
                continue

            dest_dir = raw_dir / slug
            dest_dir.mkdir(parents=True, exist_ok=True)
            seq = imported_counts.get(primary_target["name_vi"], 0) + 1
            dest_stem = f"ext_{slug}_{seq:05d}"
            shutil.copy2(img_path, dest_dir / f"{dest_stem}{img_path.suffix.lower()}")
            (dest_dir / f"{dest_stem}.txt").write_text(
                "\n".join(remapped_lines) + "\n", encoding="utf-8"
            )
            imported_counts[primary_target["name_vi"]] = seq

        return {
            "status": "success",
            "source": str(source_path),
            "imported_classes": imported_counts,
            "unmapped_external_classes": unmapped_names,
        }
    finally:
        if extract_dir and extract_dir.exists():
            shutil.rmtree(extract_dir, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Import & ánh xạ dataset YOLO ngoài về 39 nhãn tiếng Việt")
    parser.add_argument("--source", type=Path, required=True, help="Thư mục hoặc file .zip dataset YOLO")
    parser.add_argument("--raw-dir", type=Path, default=PROJECT_ROOT / "dataset" / "raw")
    parser.add_argument("--max-per-class", type=int, default=200)
    args = parser.parse_args()

    result = import_external_yolo_dataset(
        source_path=args.source,
        raw_dir=args.raw_dir,
        max_per_class=args.max_per_class,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
