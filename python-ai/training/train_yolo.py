"""Huấn luyện mô hình YOLO (YOLOv8 / YOLO11) nhận diện 72 nguyên liệu nhãn tiếng Việt và xuất models/best.pt."""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_catalog(catalog_path: Path) -> dict[str, Any]:
    with open(catalog_path, "r", encoding="utf-8") as f:
        return json.load(f)


def resolve_base_weights(base_weights: str | Path) -> str:
    """Cho phép truyền đường dẫn file cục bộ hoặc tên checkpoint chuẩn của Ultralytics (vd: yolo11s.pt, yolov8s.pt)."""
    raw_str = str(base_weights).strip()
    candidate = Path(raw_str)
    if candidate.exists():
        return str(candidate)
    local_pretrained = PROJECT_ROOT / "models" / "pretrained" / candidate.name
    if local_pretrained.exists():
        return str(local_pretrained)
    return raw_str


def train_model(
    data_yaml: Path,
    base_weights: str | Path,
    output_pt: Path,
    epochs: int = 100,
    imgsz: int = 640,
    batch: int = 16,
    device: str = "auto",
    patience: int = 25,
    lr0: float = 0.01,
    mosaic: float = 1.0,
    mixup: float = 0.12,
    copy_paste: float = 0.25,
    close_mosaic: int = 15,
    cos_lr: bool = True,
    workers: int = 4,
    run_name: str = "ingredient_vi_yolo",
) -> dict[str, Any]:
    """Chạy transfer learning YOLOv8/YOLO11 tối ưu cho nhận diện đa nguyên liệu và xuất best.pt."""
    try:
        from ultralytics import YOLO  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Chưa cài ultralytics/torch. Hãy chạy `pip install -r python-ai/requirements.txt` "
            "hoặc train trên Google Colab bằng notebooks/Train_YOLOv8_Ingredients_VI.ipynb."
        ) from exc

    if not data_yaml.exists():
        raise FileNotFoundError(f"Không tìm thấy dataset.yaml tại {data_yaml}")

    weights_arg = resolve_base_weights(base_weights)
    run_project = PROJECT_ROOT / "runs"

    model = YOLO(weights_arg)
    train_kwargs: dict[str, Any] = {
        "data": str(data_yaml),
        "epochs": epochs,
        "imgsz": imgsz,
        "batch": batch,
        "patience": patience,
        "project": str(run_project),
        "name": run_name,
        "exist_ok": True,
        "optimizer": "auto",
        "lr0": lr0,
        "lrf": 0.01,
        "cos_lr": cos_lr,
        "warmup_epochs": 3.0,
        "hsv_h": 0.015,
        "hsv_s": 0.55,
        "hsv_v": 0.38,
        "degrees": 12.0,
        "translate": 0.12,
        "scale": 0.6,
        "fliplr": 0.5,
        "mosaic": mosaic,
        "mixup": mixup,
        "copy_paste": copy_paste,
        "close_mosaic": close_mosaic,
        "workers": workers,
        "amp": True,
    }
    if device != "auto":
        train_kwargs["device"] = device

    results = model.train(**train_kwargs)

    save_dir = Path(getattr(results, "save_dir", run_project / run_name))
    trained_best = save_dir / "weights" / "best.pt"
    if not trained_best.exists():
        raise FileNotFoundError(f"Không thấy checkpoint best.pt sau huấn luyện tại {trained_best}")

    output_pt.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(trained_best, output_pt)

    catalog = load_catalog(PROJECT_ROOT / "config" / "ingredients_vi.json")
    metrics_dict = {}
    if hasattr(results, "results_dict"):
        metrics_dict = {k: round(float(v), 4) for k, v in results.results_dict.items()}

    model_info = {
        "model_file": output_pt.name,
        "base_weights": weights_arg,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "epochs": epochs,
        "imgsz": imgsz,
        "batch": batch,
        "cos_lr": cos_lr,
        "mosaic": mosaic,
        "mixup": mixup,
        "copy_paste": copy_paste,
        "num_classes": len(catalog["classes"]),
        "labels_vi": {str(c["id"]): c["name_vi"] for c in catalog["classes"]},
        "metrics": metrics_dict,
    }
    info_path = output_pt.parent / "model_info.json"
    info_path.write_text(json.dumps(model_info, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "status": "success",
        "best_pt": str(output_pt),
        "model_info": str(info_path),
        "num_classes": len(catalog["classes"]),
        "metrics": metrics_dict,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Huấn luyện YOLOv8/YOLO11 xuất file best.pt nhãn tiếng Việt (72 lớp)"
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=PROJECT_ROOT / "dataset" / "processed" / "dataset.yaml",
        help="Đường dẫn tới dataset.yaml",
    )
    parser.add_argument(
        "--base-weights",
        type=str,
        default="yolo11s.pt",
        help="Trọng số nền tảng pretrained (vd: yolo11s.pt, yolo11m.pt, yolov8s.pt, yolov8m.pt, yolov8n.pt)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "models" / "best.pt",
        help="Đường dẫn xuất file .pt cuối",
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--lr0", type=float, default=0.01)
    parser.add_argument("--mosaic", type=float, default=1.0)
    parser.add_argument("--mixup", type=float, default=0.12)
    parser.add_argument("--copy-paste", type=float, default=0.25)
    parser.add_argument("--close-mosaic", type=int, default=15)
    parser.add_argument("--no-cos-lr", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--run-name", type=str, default="ingredient_vi_yolo")
    args = parser.parse_args()

    summary = train_model(
        data_yaml=args.data,
        base_weights=args.base_weights,
        output_pt=args.output,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        patience=args.patience,
        lr0=args.lr0,
        mosaic=args.mosaic,
        mixup=args.mixup,
        copy_paste=args.copy_paste,
        close_mosaic=args.close_mosaic,
        cos_lr=not args.no_cos_lr,
        workers=args.workers,
        run_name=args.run_name,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
