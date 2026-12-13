"""Module phân loại 81 món ăn tiếng Việt sử dụng YOLO11/YOLOv8 Classification."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class DishClassifier:
    """Bộ phân loại ảnh món ăn đã chế biến theo danh mục 81 món tiếng Việt."""

    def __init__(
        self,
        weights_path: Path | None = None,
        catalog_path: Path | None = None,
        ingredients_map_path: Path | None = None,
        imgsz: int = 224,
    ) -> None:
        self.weights_path = self._resolve_weights(weights_path)
        self.catalog_path = catalog_path or (PROJECT_ROOT / "config" / "dishes_vi.json")
        self.ingredients_map_path = ingredients_map_path or (PROJECT_ROOT / "config" / "dish_ingredients_map.json")
        self.imgsz = imgsz
        self.catalog = self._load_catalog()
        self.by_slug = {c["slug"]: c for c in self.catalog.get("classes", [])}
        self.ingredients_by_slug = self._load_ingredients_map()
        self._model = None

    def _load_ingredients_map(self) -> dict[str, list[str]]:
        if not self.ingredients_map_path.exists():
            return {}
        data = json.loads(self.ingredients_map_path.read_text(encoding="utf-8"))
        return {
            slug: info.get("ingredients", [])
            for slug, info in data.get("dishes", {}).items()
        }

    @staticmethod
    def _resolve_weights(custom_path: Path | None) -> Path:
        if custom_path is not None:
            return Path(custom_path)
        models_dir = PROJECT_ROOT / "models"
        for candidate in ("best_dish_cls.onnx", "best_dish_cls.pt"):
            p = models_dir / candidate
            if p.exists():
                return p
        return models_dir / "best_dish_cls.pt"

    def _load_catalog(self) -> dict[str, Any]:
        if not self.catalog_path.exists():
            return {"num_classes": 0, "classes": []}
        return json.loads(self.catalog_path.read_text(encoding="utf-8"))

    @property
    def is_ready(self) -> bool:
        return self.weights_path.exists()

    def _ensure_model(self):
        if self._model is not None:
            return self._model
        if not self.weights_path.exists():
            raise RuntimeError(
                f"Chưa có model nhận diện món ăn tại {self.weights_path}. "
                "Hãy train bằng Train_YOLO_Dishes_VI.ipynb trên Colab và chép best_dish_cls.pt vào models/."
            )
        from ultralytics import YOLO  # type: ignore

        self._model = YOLO(str(self.weights_path))
        return self._model

    def predict(self, image_path: Path, top_k: int = 5) -> dict[str, Any]:
        t0 = time.perf_counter()
        model = self._ensure_model()
        results = model.predict(source=str(image_path), imgsz=self.imgsz, verbose=False)
        if not results or results[0].probs is None:
            raise RuntimeError("Model phân loại món ăn không trả về xác suất.")

        probs = results[0].probs
        names = {int(k): str(v) for k, v in model.names.items()}
        top_indices = probs.top5 if hasattr(probs, "top5") else []
        top_confs = probs.top5conf.tolist() if hasattr(probs, "top5conf") else []

        predictions: list[dict[str, Any]] = []
        for idx, conf in zip(top_indices[:top_k], top_confs[:top_k]):
            slug = names.get(int(idx), str(idx))
            meta = self.by_slug.get(slug, {})
            predictions.append(
                {
                    "class_id": int(idx),
                    "recipe_id": meta.get("recipe_id"),
                    "slug": slug,
                    "name_vi": meta.get("name_vi", slug),
                    "dish_type": meta.get("dish_type"),
                    "confidence": round(float(conf), 4),
                    "ingredients": self.ingredients_by_slug.get(slug, []),
                }
            )

        best = predictions[0] if predictions else None
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "status": "success",
            "model_file": self.weights_path.name,
            "inference_ms": elapsed_ms,
            "detected_dish": best["name_vi"] if best else None,
            "recipe_id": best["recipe_id"] if best else None,
            "confidence": best["confidence"] if best else 0.0,
            "detected_ingredients": best["ingredients"] if best else [],
            "top_predictions": predictions,
        }
