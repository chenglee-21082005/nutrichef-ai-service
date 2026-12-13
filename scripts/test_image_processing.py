"""Chạy kiểm tra nhanh toàn bộ pipeline Xử lý ảnh (không cần gọi YOLO) trên 1 ảnh bất kỳ."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PYTHON_AI_ROOT = PROJECT_ROOT / "python-ai"
if str(PYTHON_AI_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_AI_ROOT))

from image_processing.pipeline import PreprocessConfig, run_preprocessing_pipeline  # noqa: E402
from image_processing.visualizer import save_pipeline_artifacts  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Kiểm thử pipeline Xử lý ảnh và xuất ảnh từng bước")
    parser.add_argument("--image", type=Path, required=True, help="Ảnh đầu vào")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "python-ai" / "outputs" / "ip_demo")
    args = parser.parse_args()

    res = run_preprocessing_pipeline(args.image, PreprocessConfig(), collect_steps=True)
    saved = save_pipeline_artifacts(args.out_dir, res.steps)

    report = {
        "applied_steps": res.applied_steps,
        "roi_boxes": res.roi_boxes,
        "metrics": res.metrics,
        "saved_files": saved,
        "output_dir": str(args.out_dir),
    }
    (args.out_dir / "report_metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
