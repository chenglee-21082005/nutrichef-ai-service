"""Đánh giá hiệu năng mô hình .pt trên tập kiểm thử (mAP, Precision, Recall, độ trễ)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def evaluate_pt_model(
    weights_path: Path,
    data_yaml: Path,
    split: str = "test",
    imgsz: int = 640,
    conf: float = 0.25,
) -> dict[str, Any]:
    """Đánh giá model .pt theo từng lớp nguyên liệu tiếng Việt."""
    try:
        from ultralytics import YOLO  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Chưa cài ultralytics/torch. Hãy chạy `pip install -r python-ai/requirements.txt`."
        ) from exc

    if not weights_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file trọng số: {weights_path}")
    if not data_yaml.exists():
        raise FileNotFoundError(f"Không tìm thấy file cấu hình dataset: {data_yaml}")

    model = YOLO(str(weights_path))
    val_res = model.val(data=str(data_yaml), split=split, imgsz=imgsz, conf=conf)

    box_metrics = getattr(val_res, "box", None)
    summary = {
        "weights": str(weights_path),
        "split": split,
        "map50": round(float(getattr(box_metrics, "map50", 0.0)), 4),
        "map50_95": round(float(getattr(box_metrics, "map", 0.0)), 4),
        "precision": round(float(getattr(box_metrics, "mp", 0.0)), 4),
        "recall": round(float(getattr(box_metrics, "mr", 0.0)), 4),
        "speed_ms": getattr(val_res, "speed", {}),
        "names": getattr(model, "names", {}),
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Đánh giá file .pt nhận diện nguyên liệu")
    parser.add_argument("--weights", type=Path, default=PROJECT_ROOT / "models" / "best.pt")
    parser.add_argument(
        "--data",
        type=Path,
        default=PROJECT_ROOT / "dataset" / "processed" / "dataset.yaml",
    )
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    args = parser.parse_args()

    result = evaluate_pt_model(
        weights_path=args.weights,
        data_yaml=args.data,
        split=args.split,
        imgsz=args.imgsz,
        conf=args.conf,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
