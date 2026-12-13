"""Pipeline 1 lệnh xây dựng đầy đủ dataset nguyên liệu tiếng Việt (72 lớp) để huấn luyện YOLO.

Các bước tự động:
1. Tải ảnh + bounding box thật từ Open Images V6/V7 (validation/test, hoặc kèm train).
2. Thu thập ảnh bổ sung từ Bing, Wikimedia Commons & Openverse cho các lớp còn thiếu.
3. Rà soát ngữ nghĩa CLIP, lọc ảnh mờ/lẫn vật thể & khử trùng lặp (`dataset_audit.py`).
4. Tự động gán nhãn bounding box sát vật thể (YOLO-World tùy chọn + GrabCut/HSV) cho ảnh chưa có .txt.
5. Chuẩn hóa & chia tập phân tầng train/val/test (`prepare_dataset.py`).
6. Sinh cảnh ghép đa nguyên liệu (3..12 nguyên liệu/ảnh) chống rò rỉ dữ liệu cho train/val/test.
7. Tùy chọn tăng cường tĩnh tập train (`augment_dataset.py`, mặc định chỉ bật khi được yêu cầu
   vì YOLO đã có augmentation động mosaic/mixup/copy_paste mạnh hơn và tránh overfit).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PYTHON_AI_ROOT = Path(__file__).resolve().parents[1]
if str(PYTHON_AI_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_AI_ROOT))

from data_prep.augment_dataset import augment_training_split  # noqa: E402
from data_prep.auto_label_boxes import auto_label_raw_directory  # noqa: E402
from data_prep.collect_web_images import collect_web_images  # noqa: E402
from data_prep.dataset_audit import audit_raw_dataset  # noqa: E402
from data_prep.dataset_common import PROJECT_ROOT  # noqa: E402
from data_prep.dataset_quality import clean_raw_dataset_quality  # noqa: E402
from data_prep.fetch_openimages import fetch_openimages  # noqa: E402
from data_prep.generate_multi_ingredient_scenes import generate_multi_ingredient_for_split  # noqa: E402
from data_prep.import_yolo_dataset import import_external_yolo_dataset  # noqa: E402
from data_prep.prepare_dataset import prepare_dataset  # noqa: E402
from data_prep.semantic_filter_clip import filter_raw_dataset_semantically  # noqa: E402


def build_full_dataset(
    raw_dir: Path,
    processed_dir: Path,
    target_per_class: int = 80,
    openimages_splits: tuple[str, ...] = ("validation", "test"),
    extra_yolo_sources: list[Path] | None = None,
    skip_openimages: bool = False,
    skip_web: bool = False,
    skip_clip: bool = False,
    use_yolo_world: bool = False,
    multi_scenes_train: int = 1200,
    multi_scenes_val: int = 150,
    multi_scenes_test: int = 120,
    skip_augment: bool = True,
) -> dict[str, Any]:
    """Chạy trọn bộ quy trình tải -> lọc -> gán nhãn sát -> chia tập -> ghép đa nguyên liệu."""
    summary: dict[str, Any] = {}

    if extra_yolo_sources:
        imported = []
        for src in extra_yolo_sources:
            imported.append(
                import_external_yolo_dataset(
                    source_path=src,
                    raw_dir=raw_dir,
                    max_per_class=target_per_class,
                )
            )
        summary["external_yolo_imports"] = imported

    if not skip_openimages:
        print("[1/7] Đang tải dữ liệu Open Images (kèm bounding box thật)...", flush=True)
        summary["openimages"] = fetch_openimages(
            raw_dir=raw_dir,
            cache_dir=raw_dir.parent / "_cache_openimages",
            target_per_class=target_per_class,
            splits=openimages_splits,
        )

    if not skip_web:
        print("[2/7] Đang tải bổ sung ảnh từ Bing, Wikimedia Commons & Openverse...", flush=True)
        summary["web_collection"] = collect_web_images(
            raw_dir=raw_dir,
            target_per_class=target_per_class,
            use_clip=not skip_clip,
        )

    print("[3/7] Đang rà soát ngữ nghĩa CLIP, lọc ảnh mờ & khử trùng lặp...", flush=True)
    if not skip_clip:
        try:
            summary["semantic_filter"] = filter_raw_dataset_semantically(
                raw_dir=raw_dir,
                apply_changes=True,
            )
        except Exception as exc:
            summary["semantic_filter"] = {"status": "skipped", "reason": str(exc)}
    else:
        summary["semantic_filter"] = {"status": "skipped", "reason": "skip_clip=True"}

    summary["quality_filter"] = clean_raw_dataset_quality(
        raw_dir=raw_dir,
        min_sharpness=55.0,
        isolate_small_boxes=True,
        apply_changes=True,
    )
    summary["audit"] = audit_raw_dataset(
        raw_dir=raw_dir,
        min_per_class=max(20, int(target_per_class * 0.5)),
        max_per_class=target_per_class,
        fix=True,
    )

    print("[4/7] Đang gán nhãn bounding box sát vật thể cho ảnh chưa có .txt...", flush=True)
    summary["auto_label"] = auto_label_raw_directory(
        raw_dir=raw_dir,
        use_yolo_world=use_yolo_world,
        overwrite_existing=False,
    )

    print("[5/7] Đang chia tập phân tầng train/val/test...", flush=True)
    summary["prepared"] = prepare_dataset(
        raw_dir=raw_dir,
        output_dir=processed_dir,
        train_ratio=0.75,
        val_ratio=0.15,
        auto_label=True,
    )

    print("[6/7] Đang sinh ảnh ghép đa nguyên liệu (3-12 nguyên liệu/ảnh)...", flush=True)
    summary["multi_ingredient_scenes"] = {
        "train": generate_multi_ingredient_for_split(
            processed_dir, "train", multi_scenes_train, seed=42
        ),
        "val": generate_multi_ingredient_for_split(
            processed_dir, "val", multi_scenes_val, seed=43
        ),
        "test": generate_multi_ingredient_for_split(
            processed_dir, "test", multi_scenes_test, seed=44
        ),
    }

    if not skip_augment:
        print("[7/7] Đang tăng cường tĩnh dữ liệu ảnh trên tập train...", flush=True)
        summary["augmented"] = augment_training_split(processed_dir)
    else:
        summary["augmented"] = {"status": "skipped_prefer_online_yolo_augmentation"}

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Xây dựng tự động bộ dataset đầy đủ 72 nguyên liệu tiếng Việt + cảnh đa nguyên liệu"
    )
    parser.add_argument("--raw-dir", type=Path, default=PROJECT_ROOT / "dataset" / "raw")
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=PROJECT_ROOT / "dataset" / "processed",
    )
    parser.add_argument("--target-per-class", type=int, default=80)
    parser.add_argument(
        "--openimages-splits",
        nargs="+",
        default=["validation", "test"],
        choices=["validation", "test", "train"],
    )
    parser.add_argument(
        "--extra-yolo",
        type=Path,
        nargs="*",
        default=None,
        help="Đường dẫn thêm thư mục/zip YOLO từ Roboflow/Kaggle",
    )
    parser.add_argument("--skip-openimages", action="store_true")
    parser.add_argument("--skip-web", action="store_true")
    parser.add_argument("--skip-clip", action="store_true")
    parser.add_argument("--use-yolo-world", action="store_true")
    parser.add_argument("--multi-train", type=int, default=1200)
    parser.add_argument("--multi-val", type=int, default=150)
    parser.add_argument("--multi-test", type=int, default=120)
    parser.add_argument(
        "--static-augment",
        action="store_true",
        help="Bật thêm tăng cường tĩnh trên đĩa (mặc định dùng tăng cường động của YOLO)",
    )
    args = parser.parse_args()

    res = build_full_dataset(
        raw_dir=args.raw_dir,
        processed_dir=args.processed_dir,
        target_per_class=args.target_per_class,
        openimages_splits=tuple(args.openimages_splits),
        extra_yolo_sources=args.extra_yolo,
        skip_openimages=args.skip_openimages,
        skip_web=args.skip_web,
        skip_clip=args.skip_clip,
        use_yolo_world=args.use_yolo_world,
        multi_scenes_train=args.multi_train,
        multi_scenes_val=args.multi_val,
        multi_scenes_test=args.multi_test,
        skip_augment=not args.static_augment,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
