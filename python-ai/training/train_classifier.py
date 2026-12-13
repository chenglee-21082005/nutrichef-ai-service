"""Huấn luyện bộ phân loại ảnh nguyên liệu (YOLOv8-cls) từ thư mục dataset/raw theo từng lớp.

- Không cần bbox: dùng ảnh gốc theo thư mục lớp (slug).
- Ảnh có bbox (.txt) được cắt thêm vùng bbox để làm mẫu train bổ sung (giúp phân loại từng vùng khi suy luận nhiều nguyên liệu).
- Xuất models/best_cls.pt và models/model_info_cls.json (nhãn tiếng Việt).
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def load_catalog(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def read_boxes(label_path: Path) -> list[tuple[float, float, float, float]]:
    boxes: list[tuple[float, float, float, float]] = []
    if not label_path.exists():
        return boxes
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        try:
            _, cx, cy, w, h = parts
            boxes.append((float(cx), float(cy), float(w), float(h)))
        except ValueError:
            continue
    return boxes


def crop_by_box(img: Image.Image, box: tuple[float, float, float, float], pad: float = 0.05) -> Image.Image | None:
    cx, cy, w, h = box
    iw, ih = img.size
    x1 = max(0, int((cx - w / 2 - pad) * iw))
    y1 = max(0, int((cy - h / 2 - pad) * ih))
    x2 = min(iw, int((cx + w / 2 + pad) * iw))
    y2 = min(ih, int((cy + h / 2 + pad) * ih))
    if x2 - x1 < 32 or y2 - y1 < 32:
        return None
    return img.crop((x1, y1, x2, y2))


def build_cls_dataset(
    raw_dir: Path,
    out_dir: Path,
    seed: int = 42,
    train_ratio: float = 0.7,
    val_ratio: float = 0.2,
    add_bbox_crops: bool = True,
) -> dict[str, Any]:
    """Chia phân tầng train/val/test theo ảnh gốc, chỉ thêm crop bbox vào train."""
    if out_dir.exists():
        shutil.rmtree(out_dir)
    rng = random.Random(seed)
    counts = {"train": 0, "val": 0, "test": 0, "train_crops": 0}
    class_dirs = sorted(d for d in raw_dir.iterdir() if d.is_dir() and not d.name.startswith("_"))

    for cdir in class_dirs:
        imgs = sorted(p for p in cdir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
        rng.shuffle(imgs)
        n = len(imgs)
        if n == 0:
            continue
        n_test = max(1, round(n * (1 - train_ratio - val_ratio)))
        n_val = max(1, round(n * val_ratio))
        splits = {
            "test": imgs[:n_test],
            "val": imgs[n_test : n_test + n_val],
            "train": imgs[n_test + n_val :],
        }
        for split, items in splits.items():
            dst_dir = out_dir / split / cdir.name
            dst_dir.mkdir(parents=True, exist_ok=True)
            for p in items:
                try:
                    with Image.open(p) as im:
                        im.convert("RGB").save(dst_dir / f"{p.stem}.jpg", quality=95)
                    counts[split] += 1
                    if split == "train" and add_bbox_crops:
                        boxes = read_boxes(p.with_suffix(".txt"))
                        with Image.open(p) as im:
                            rgb = im.convert("RGB")
                            for i, box in enumerate(boxes[:3]):
                                crop = crop_by_box(rgb, box)
                                if crop is not None:
                                    crop.save(dst_dir / f"{p.stem}_crop{i}.jpg", quality=95)
                                    counts["train_crops"] += 1
                except Exception:
                    continue
    counts["classes"] = len(class_dirs)
    return counts


def train_classifier(
    data_dir: Path,
    base_weights: str,
    output_pt: Path,
    epochs: int = 60,
    imgsz: int = 224,
    batch: int = 32,
    device: str = "auto",
    patience: int = 15,
    catalog_path: Path | None = None,
    run_name: str = "ingredient_cls",
    info_output: Path | None = None,
) -> dict[str, Any]:
    try:
        from ultralytics import YOLO  # type: ignore
    except ImportError as exc:
        raise RuntimeError("Chưa cài ultralytics/torch.") from exc

    run_project = PROJECT_ROOT / "runs"
    model = YOLO(base_weights)
    kwargs: dict[str, Any] = {
        "data": str(data_dir),
        "epochs": epochs,
        "imgsz": imgsz,
        "batch": batch,
        "patience": patience,
        "cos_lr": True,
        "project": str(run_project),
        "name": run_name,
        "exist_ok": True,
        "fliplr": 0.5,
        "hsv_h": 0.015,
        "hsv_s": 0.5,
        "hsv_v": 0.35,
        "degrees": 15.0,
        "scale": 0.5,
        "erasing": 0.3,
    }
    if device != "auto":
        kwargs["device"] = device
    results = model.train(**kwargs)

    save_dir = Path(getattr(results, "save_dir", run_project / run_name))
    trained_best = save_dir / "weights" / "best.pt"
    if not trained_best.exists():
        raise FileNotFoundError(f"Không thấy best.pt tại {trained_best}")
    output_pt.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(trained_best, output_pt)

    best_model = YOLO(str(output_pt))
    names = {int(k): str(v) for k, v in best_model.names.items()}
    catalog = load_catalog(catalog_path or (PROJECT_ROOT / "config" / "ingredients_vi.json"))
    by_slug = {c["slug"]: c for c in catalog["classes"]}
    labels_vi = {str(i): by_slug[slug]["name_vi"] for i, slug in names.items() if slug in by_slug}

    test_metrics: dict[str, float] = {}
    if (data_dir / "test").exists():
        val_res = best_model.val(data=str(data_dir), split="test", imgsz=imgsz, batch=batch)
        test_metrics = {
            "top1": round(float(val_res.top1), 4),
            "top5": round(float(val_res.top5), 4),
        }

    info = {
        "model_file": output_pt.name,
        "task": "classify",
        "base_weights": base_weights,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "epochs": epochs,
        "imgsz": imgsz,
        "num_classes": len(names),
        "class_slugs": {str(i): s for i, s in names.items()},
        "labels_vi": labels_vi,
        "test_metrics": test_metrics,
    }
    info_path = info_output or (output_pt.parent / "model_info_cls.json")
    info_path.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"status": "success", "best_pt": str(output_pt), "model_info": str(info_path), "test_metrics": test_metrics}


def main() -> None:
    parser = argparse.ArgumentParser(description="Huấn luyện bộ phân loại ảnh (YOLOv8/YOLO11-cls)")
    parser.add_argument("--raw-dir", type=Path, default=PROJECT_ROOT / "dataset" / "raw")
    parser.add_argument("--cls-dir", type=Path, default=PROJECT_ROOT / "dataset" / "cls")
    parser.add_argument("--catalog", type=Path, default=PROJECT_ROOT / "config" / "ingredients_vi.json")
    parser.add_argument("--base-weights", type=str, default="yolov8s-cls.pt")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "models" / "best_cls.pt")
    parser.add_argument("--info-output", type=Path, default=None)
    parser.add_argument("--run-name", type=str, default="ingredient_cls")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--imgsz", type=int, default=224)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-bbox-crops", action="store_true")
    args = parser.parse_args()

    counts = build_cls_dataset(
        raw_dir=args.raw_dir,
        out_dir=args.cls_dir,
        seed=args.seed,
        add_bbox_crops=not args.no_bbox_crops,
    )
    print("Dataset phân loại:", json.dumps(counts, ensure_ascii=False))

    summary = train_classifier(
        data_dir=args.cls_dir,
        base_weights=args.base_weights,
        output_pt=args.output,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        patience=args.patience,
        catalog_path=args.catalog,
        run_name=args.run_name,
        info_output=args.info_output,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
