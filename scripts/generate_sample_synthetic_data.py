"""Sinh bộ ảnh mẫu tổng hợp (synthetic) để kiểm thử nhanh pipeline Xử lý ảnh và quy trình train YOLO.

Lưu ý: Bộ ảnh này chỉ phục vụ kiểm thử kỹ thuật (dry-run pipeline prepare -> augment -> train -> detect),
để mô hình `.pt` nhận diện chính xác ảnh thực tế ngoài đời cần dùng ảnh thật (hoặc Roboflow/Google Images).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SAMPLE_SPECS = [
    ("ca_chua", (215, 45, 40), "circle"),
    ("ca_rot", (235, 115, 25), "rect"),
    ("dua_chuot", (48, 145, 55), "rect"),
    ("trung", (238, 212, 175), "circle"),
    ("chanh", (85, 175, 55), "circle"),
    ("tao", (200, 38, 45), "circle"),
]


def create_synthetic_sample(color: tuple[int, int, int], shape: str, idx: int, seed: int) -> Image.Image:
    rng = np.random.default_rng(seed + idx)
    # Nền bàn bếp sáng có nhiễu nhẹ
    bg = np.full((480, 640, 3), 232, dtype=np.int16)
    bg += rng.integers(-6, 7, size=(480, 640, 3))
    bg = np.clip(bg, 0, 255).astype(np.uint8)

    img = Image.fromarray(bg)
    draw = ImageDraw.Draw(img)

    cx = int(rng.integers(200, 440))
    cy = int(rng.integers(160, 320))
    rw = int(rng.integers(75, 130))
    rh = int(rng.integers(65, 120))

    if shape == "circle":
        draw.ellipse([cx - rw, cy - rh, cx + rw, cy + rh], fill=color, outline=(40, 40, 40), width=2)
    else:
        draw.rounded_rectangle([cx - rw, cy - rh // 2, cx + rw, cy + rh // 2], radius=24, fill=color)

    return img


def main() -> None:
    parser = argparse.ArgumentParser(description="Tạo ảnh mẫu để dry-run pipeline Xử lý ảnh")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "dataset" / "raw")
    parser.add_argument("--per-class", type=int, default=6)
    args = parser.parse_args()

    total = 0
    for c_idx, (slug, color, shape) in enumerate(SAMPLE_SPECS):
        cls_dir = args.out_dir / slug
        cls_dir.mkdir(parents=True, exist_ok=True)
        for i in range(args.per_class):
            img = create_synthetic_sample(color, shape, i, seed=100 * (c_idx + 1))
            img.save(cls_dir / f"{slug}_{i+1:02d}.jpg", format="JPEG", quality=92)
            total += 1

    print(f"Đã tạo {total} ảnh mẫu tổng hợp tại {args.out_dir}")


if __name__ == "__main__":
    main()
