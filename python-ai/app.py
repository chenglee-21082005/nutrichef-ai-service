"""Flask AI Service cho module Nhận diện Nguyên liệu (Môn Nhập môn Xử lý ảnh).

Endpoints:
- GET  /health
- GET  /labels
- POST /detect/image
- POST /process/steps
- GET  /artifacts/<job_id>/<filename>
"""

from __future__ import annotations

import json
import os
import sys
import uuid
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PYTHON_AI_ROOT = Path(__file__).resolve().parent
if str(PYTHON_AI_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_AI_ROOT))

from image_processing.pipeline import HAS_CV2, PreprocessConfig, run_preprocessing_pipeline  # noqa: E402
from image_processing.visualizer import save_pipeline_artifacts  # noqa: E402
from dish_classifier import DishClassifier  # noqa: E402
from inference import IngredientDetector  # noqa: E402
from voice_detector import VoiceIngredientDetector  # noqa: E402

UPLOAD_DIR = PYTHON_AI_ROOT / "temp_uploads"
OUTPUT_DIR = PYTHON_AI_ROOT / "outputs"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

app = Flask(__name__)
CORS(app)

custom_weights = os.environ.get("YOLO_WEIGHTS_PATH")
detector = IngredientDetector(weights_path=Path(custom_weights) if custom_weights else None)
custom_dish_weights = os.environ.get("YOLO_DISH_WEIGHTS_PATH")
dish_classifier = DishClassifier(weights_path=Path(custom_dish_weights) if custom_dish_weights else None)
backend_ing_url = os.environ.get("BACKEND_INGREDIENTS_URL", "http://localhost:3000/api/internal/all-ingredients")
voice_detector = VoiceIngredientDetector(backend_ingredients_url=backend_ing_url)


def _is_truthy(value: str | None, default: bool = True) -> bool:
    if value is None:
        return default
    return str(value).strip().lower() not in {"0", "false", "no", "off"}


def _check_pkg(mod_name: str) -> bool:
    try:
        __import__(mod_name)
        return True
    except ImportError:
        return False


def _save_uploaded_image() -> Path:
    if "file" not in request.files:
        raise ValueError("Thiếu trường file trong request multipart/form-data")

    file = request.files["file"]
    if not file or not file.filename:
        raise ValueError("Tên file không hợp lệ")

    safe_name = secure_filename(file.filename) or "upload.jpg"
    ext = Path(safe_name).suffix.lower() or ".jpg"
    if ext not in ALLOWED_EXTENSIONS:
        ext = ".jpg"

    temp_path = UPLOAD_DIR / f"{uuid.uuid4().hex}{ext}"
    file.save(temp_path)
    return temp_path


@app.get("/health")
def health() -> tuple:
    return jsonify(
        {
            "status": "ok",
            "service": "nhap-mon-xu-ly-anh-ai",
            "model_file": detector.weights_path.name,
            "model_mode": detector.model_mode,
            "num_classes": len(detector.classes_by_id),
            "dish_model_ready": dish_classifier.is_ready,
            "num_dish_classes": len(dish_classifier.catalog.get("classes", [])),
            "opencv_available": HAS_CV2,
            "torch_available": _check_pkg("torch"),
            "ultralytics_available": _check_pkg("ultralytics"),
        }
    ), 200


@app.get("/labels")
def labels() -> tuple:
    return jsonify(
        {
            "status": "success",
            "num_classes": len(detector.catalog.get("classes", [])),
            "classes": detector.catalog.get("classes", []),
        }
    ), 200


@app.get("/dishes")
def dishes() -> tuple:
    return jsonify(
        {
            "status": "success",
            "model_ready": dish_classifier.is_ready,
            "num_classes": len(dish_classifier.catalog.get("classes", [])),
            "classes": dish_classifier.catalog.get("classes", []),
        }
    ), 200


@app.post("/detect/dish")
def detect_dish() -> tuple:
    temp_path: Path | None = None
    try:
        temp_path = _save_uploaded_image()
        top_k = int(request.args.get("top_k", request.form.get("top_k", 5)))
        result = dish_classifier.predict(image_path=temp_path, top_k=max(1, min(top_k, 5)))
        return jsonify(result), 200
    except ValueError as err:
        return jsonify({"status": "error", "error": str(err)}), 400
    except RuntimeError as err:
        return jsonify({"status": "error", "error": str(err)}), 503
    except Exception as err:
        return jsonify({"status": "error", "error": str(err)}), 500
    finally:
        if temp_path and temp_path.exists():
            try:
                temp_path.unlink()
            except OSError:
                pass


@app.post("/detect/voice")
def detect_voice() -> tuple:
    if "file" not in request.files:
        return jsonify({"status": "error", "error": "No file"}), 400
    file = request.files["file"]
    if not file or not file.filename:
        return jsonify({"status": "error", "error": "Tên file không hợp lệ"}), 400

    safe_name = secure_filename(file.filename) or "audio.m4a"
    ext = Path(safe_name).suffix.lower() or ".m4a"
    temp_path = UPLOAD_DIR / f"{uuid.uuid4().hex}{ext}"
    file.save(temp_path)
    try:
        payload, status_code = voice_detector.predict(temp_path, UPLOAD_DIR)
        return jsonify(payload), status_code
    except Exception as err:
        return jsonify({"status": "error", "error": str(err)}), 500
    finally:
        if temp_path.exists():
            try:
                temp_path.unlink()
            except OSError:
                pass


@app.post("/detect/image")
def detect_image() -> tuple:
    temp_path: Path | None = None
    try:
        temp_path = _save_uploaded_image()
        conf = float(request.args.get("conf", request.form.get("conf", 0.25)))
        iou = float(request.args.get("iou", request.form.get("iou", 0.45)))
        preprocess = _is_truthy(request.args.get("preprocess", request.form.get("preprocess")), True)
        multi_pass = _is_truthy(request.args.get("multi_pass", request.form.get("multi_pass")), True)
        tiled_sahi = _is_truthy(request.args.get("tiled_sahi", request.form.get("tiled_sahi")), True)
        save_steps = _is_truthy(request.args.get("save_steps", request.form.get("save_steps")), True)

        job_id = uuid.uuid4().hex[:12]
        job_dir = (OUTPUT_DIR / job_id) if save_steps else None

        result = detector.predict(
            image_path=temp_path,
            conf=conf,
            iou=iou,
            preprocess=preprocess,
            multi_pass=multi_pass,
            tiled_sahi=tiled_sahi,
            save_steps_dir=job_dir,
        )

        if save_steps and job_dir is not None:
            artifacts = result["image_processing"].get("artifacts", {})
            result["image_processing"]["job_id"] = job_id
            result["image_processing"]["artifact_urls"] = {
                key: f"/artifacts/{job_id}/{fname}" for key, fname in artifacts.items()
            }

        return jsonify(result), 200
    except ValueError as err:
        return jsonify({"status": "error", "error": str(err)}), 400
    except RuntimeError as err:
        return jsonify({"status": "error", "error": str(err)}), 503
    except Exception as err:
        return jsonify({"status": "error", "error": str(err)}), 500
    finally:
        if temp_path and temp_path.exists():
            try:
                temp_path.unlink()
            except OSError:
                pass


@app.post("/process/steps")
def process_steps_only() -> tuple:
    """Chạy riêng pipeline Xử lý ảnh (không cần YOLO) và xuất ảnh các bước."""
    temp_path: Path | None = None
    try:
        temp_path = _save_uploaded_image()
        job_id = uuid.uuid4().hex[:12]
        job_dir = OUTPUT_DIR / job_id

        prep_res = run_preprocessing_pipeline(
            image_path=temp_path,
            config=PreprocessConfig(),
            collect_steps=True,
        )
        artifacts = save_pipeline_artifacts(job_dir, prep_res.steps)
        return jsonify(
            {
                "status": "success",
                "job_id": job_id,
                "applied_steps": prep_res.applied_steps,
                "roi_boxes": prep_res.roi_boxes,
                "metrics": prep_res.metrics,
                "artifact_urls": {
                    key: f"/artifacts/{job_id}/{fname}" for key, fname in artifacts.items()
                },
            }
        ), 200
    except ValueError as err:
        return jsonify({"status": "error", "error": str(err)}), 400
    except Exception as err:
        return jsonify({"status": "error", "error": str(err)}), 500
    finally:
        if temp_path and temp_path.exists():
            try:
                temp_path.unlink()
            except OSError:
                pass


@app.get("/artifacts/<job_id>/<filename>")
def get_artifact(job_id: str, filename: str):
    safe_job = secure_filename(job_id)
    safe_file = secure_filename(filename)
    return send_from_directory(OUTPUT_DIR / safe_job, safe_file)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5001"))
    print(f"Python AI Service khởi chạy tại http://0.0.0.0:{port}")
    print(f"Trọng số đang dùng: {detector.weights_path} ({detector.model_mode})")
    app.run(host="0.0.0.0", port=port, debug=False)
