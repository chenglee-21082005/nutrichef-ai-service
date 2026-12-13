"""Tăng cường dữ liệu ảnh (Data Augmentation) đồng bộ tọa độ bounding box YOLO.

Áp dụng các phép biến đổi Xử lý ảnh:
- Lật ngang (Horizontal Flip) & cập nhật x_center -> 1 - x_center
- Lật dọc (Vertical Flip) & cập nhật y_center -> 1 - y_center
- Xoay 90° / 180° / 270° & xoay chuẩn xác bounding box
- Biến đổi độ sáng / tương phản + cân bằng CLAHE (mô phỏng ánh sáng bếp khác nhau)
- Thêm nhiễu Gaussian nhẹ (tăng độ bền vững với nhiễu cảm biến camera)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PYTHON_AI_ROOT = PROJECT_ROOT / "python-ai"
if str(PYTHON_AI_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_AI_ROOT))

from image_processing.pipeline import apply_clahe_lab, load_image_rgb  # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_yolo_labels(label_path: Path) -> list[tuple[int, float, float, float, float]]:
    """Đọc danh sách nhãn YOLO (class_id, cx, cy, w, h)."""
    boxes: list[tuple[int, float, float, float, float]] = []
    if not label_path.exists():
        return boxes

    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        cid = int(float(parts[0]))
        cx, cy, bw, bh = [float(x) for x in parts[1:]]
        boxes.append((cid, cx, cy, bw, bh))
    return boxes


def format_yolo_labels(boxes: list[tuple[int, float, float, float, float]]) -> str:
    """Chuyển danh sách box thành nội dung file .txt chuẩn YOLO."""
    lines = [
        f"{cid} {min(max(cx, 0.0), 1.0):.6f} {min(max(cy, 0.0), 1.0):.6f} "
        f"{min(max(bw, 0.005), 1.0):.6f} {min(max(bh, 0.005), 1.0):.6f}"
        for cid, cx, cy, bw, bh in boxes
    ]
    return "\n".join(lines) + ("\n" if lines else "")


def flip_horizontal(
    image_rgb: np.ndarray,
    boxes: list[tuple[int, float, float, float, float]],
) -> tuple[np.ndarray, list[tuple[int, float, float, float, float]]]:
    """Lật ảnh theo chiều ngang và cập nhật tọa độ box."""
    flipped = np.ascontiguousarray(image_rgb[:, ::-1, :])
    new_boxes = [(cid, 1.0 - cx, cy, bw, bh) for cid, cx, cy, bw, bh in boxes]
    return flipped, new_boxes


def flip_vertical(
    image_rgb: np.ndarray,
    boxes: list[tuple[int, float, float, float, float]],
) -> tuple[np.ndarray, list[tuple[int, float, float, float, float]]]:
    """Lật ảnh theo chiều dọc và cập nhật tọa độ box."""
    flipped = np.ascontiguousarray(image_rgb[::-1, :, :])
    new_boxes = [(cid, cx, 1.0 - cy, bw, bh) for cid, cx, cy, bw, bh in boxes]
    return flipped, new_boxes


def rotate_90_cw(
    image_rgb: np.ndarray,
    boxes: list[tuple[int, float, float, float, float]],
) -> tuple[np.ndarray, list[tuple[int, float, float, float, float]]]:
    """Xoay ảnh 90 độ theo chiều kim đồng hồ và biến đổi bounding box."""
    rotated = np.ascontiguousarray(np.rot90(image_rgb, k=3))
    new_boxes = [(cid, 1.0 - cy, cx, bh, bw) for cid, cx, cy, bw, bh in boxes]
    return rotated, new_boxes


def adjust_brightness_contrast(
    image_rgb: np.ndarray,
    brightness_factor: float = 1.15,
    contrast_factor: float = 1.15,
) -> np.ndarray:
    """Điều chỉnh độ sáng và tương phản bằng Pillow."""
    pil_img = Image.fromarray(image_rgb)
    pil_img = ImageEnhance.Brightness(pil_img).enhance(brightness_factor)
    pil_img = ImageEnhance.Contrast(pil_img).enhance(contrast_factor)
    return np.asarray(pil_img, dtype=np.uint8)


def add_gaussian_noise(image_rgb: np.ndarray, sigma: float = 8.0, seed: int = 42) -> np.ndarray:
    """Thêm nhiễu Gaussian nhẹ mô phỏng điều kiện ánh sáng yếu."""
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, sigma, size=image_rgb.shape)
    noisy = np.clip(image_rgb.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return noisy


def augment_training_split(
    dataset_dir: Path,
    include_rot90: bool = True,
    include_clahe: bool = True,
    seed: int = 42,
) -> dict[str, int]:
    """Tạo các phiên bản tăng cường cho tập train và ghi bổ sung ảnh + nhãn."""
    img_dir = dataset_dir / "images" / "train"
    lbl_dir = dataset_dir / "labels" / "train"
    if not img_dir.exists() or not lbl_dir.exists():
        raise FileNotFoundError(f"Không tìm thấy tập train tại: {dataset_dir}")

    source_images = sorted(
        p for p in img_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS and "__aug_" not in p.stem
    )

    generated = 0
    for idx, img_path in enumerate(source_images):
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        boxes = parse_yolo_labels(lbl_path)
        if not boxes:
            continue

        img_rgb = load_image_rgb(img_path)
        variants: list[tuple[str, np.ndarray, list[tuple[int, float, float, float, float]]]] = []

        h_img, h_boxes = flip_horizontal(img_rgb, boxes)
        variants.append(("hflip", h_img, h_boxes))

        bright_img = adjust_brightness_contrast(img_rgb, brightness_factor=1.18, contrast_factor=1.12)
        variants.append(("bright", bright_img, boxes))

        dark_img = adjust_brightness_contrast(img_rgb, brightness_factor=0.82, contrast_factor=1.08)
        variants.append(("dark", dark_img, boxes))

        noisy_img = add_gaussian_noise(img_rgb, sigma=7.5, seed=seed + idx)
        variants.append(("noise", noisy_img, boxes))

        if include_clahe:
            clahe_img = apply_clahe_lab(img_rgb, clip_limit=2.0)
            variants.append(("clahe", clahe_img, boxes))

        if include_rot90:
            rot_img, rot_boxes = rotate_90_cw(img_rgb, boxes)
            variants.append(("rot90", rot_img, rot_boxes))

        for suffix, aug_rgb, aug_boxes in variants:
            out_stem = f"{img_path.stem}__aug_{suffix}"
            Image.fromarray(aug_rgb).save(img_dir / f"{out_stem}.jpg", format="JPEG", quality=92)
            (lbl_dir / f"{out_stem}.txt").write_text(format_yolo_labels(aug_boxes), encoding="utf-8")
            generated += 1

    return {"source_images": len(source_images), "augmented_created": generated}


def main() -> None:
    parser = argparse.ArgumentParser(description="Tăng cường dữ liệu ảnh cho tập train YOLOv8")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=PROJECT_ROOT / "dataset" / "processed",
        help="Thư mục dataset đã chạy prepare_dataset.py",
    )
    parser.add_argument("--no-rot90", action="store_true")
    parser.add_argument("--no-clahe", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    result = augment_training_split(
        dataset_dir=args.dataset_dir,
        include_rot90=not args.no_rot90,
        include_clahe=not args.no_clahe,
        seed=args.seed,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
