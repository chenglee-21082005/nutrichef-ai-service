"""Sinh ảnh ghép đa nguyên liệu (3 đến 12 loại nguyên liệu trong 1 ảnh) chuẩn YOLO.

Giải quyết vấn đề cốt lõi: dataset đơn lớp chỉ chứa 1 nguyên liệu/ảnh nên mô hình bị tụt recall
khi quét 1 bức ảnh có nhiều loại nguyên liệu đặt cạnh nhau trên bàn bếp hoặc trong rổ.

Cơ chế đảm bảo KHÔNG rò rỉ dữ liệu (zero leakage):
- Cảnh ghép cho tập `train` chỉ lấy mẫu từ tập `train`.
- Cảnh ghép cho tập `val` chỉ lấy mẫu từ tập `val`.
- Cảnh ghép cho tập `test` chỉ lấy mẫu từ tập `test`.

Hỗ trợ 2 phong cách ghép thực tế:
1. `copypaste`: Tách nền nguyên liệu (GrabCut + làm mềm viền alpha) -> thu phóng đa tỉ lệ + xoay nhẹ
   + chỉnh sáng nhẹ -> đặt 4..12 nguyên liệu lên nền bàn gỗ / đá marble / thớt / khay sáng tối với
   ngưỡng chồng lấn kiểm soát (IoU <= 0.14), tính chính xác tọa độ YOLO cho từng nguyên liệu.
2. `grid_mosaic`: Ghép lưới không đều 2x2, 3x2, 3x3, 4x3 (4..12 nguyên liệu khác lớp) mô phỏng
   cảnh nhiều loại thực phẩm dày đặc trên 1 khung hình.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageEnhance

PYTHON_AI_ROOT = Path(__file__).resolve().parents[1]
if str(PYTHON_AI_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_AI_ROOT))

from data_prep.auto_label_boxes import extract_foreground_rgba, xyxy_to_yolo_tuple  # noqa: E402
from data_prep.dataset_common import IMAGE_EXTS, PROJECT_ROOT  # noqa: E402
from image_processing.pipeline import load_image_rgb  # noqa: E402


def _parse_yolo_txt(label_path: Path) -> list[tuple[int, float, float, float, float]]:
    boxes: list[tuple[int, float, float, float, float]] = []
    if not label_path.exists():
        return boxes
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        try:
            cid = int(float(parts[0]))
            cx, cy, bw, bh = [float(x) for x in parts[1:]]
        except ValueError:
            continue
        if 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0:
            boxes.append((cid, cx, cy, bw, bh))
    return boxes


def _box_iou_xyxy(a: list[int], b: list[int]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / float(area_a + area_b - inter)


def _generate_kitchen_background(width: int, height: int, rng: random.Random) -> np.ndarray:
    """Sinh nền bàn bếp đa dạng (gỗ ấm, đá marble sáng, bàn xám/tối, khăn bếp caro nhẹ)."""
    style = rng.choice(["wood", "marble", "counter_light", "counter_dark", "warm_linen"])
    np_rng = np.random.default_rng(rng.randint(0, 10_000_000))

    if style == "wood":
        base = np.array(
            [rng.randint(135, 190), rng.randint(95, 145), rng.randint(60, 105)],
            dtype=np.float32,
        )
        canvas = np.tile(base, (height, width, 1))
        # Vân gỗ ngang nhẹ
        y_idx = np.linspace(0, rng.uniform(10.0, 26.0), height)[:, None, None]
        grain = np.sin(y_idx + np_rng.normal(0, 0.3, (height, 1, 1))) * rng.uniform(6.0, 14.0)
        noise = np_rng.normal(0, 4.0, (height, width, 3))
        bg = np.clip(canvas + grain + noise, 0, 255).astype(np.uint8)
        return bg

    if style == "marble":
        v = rng.randint(215, 242)
        canvas = np.full((height, width, 3), v, dtype=np.float32)
        xs = np.linspace(0, rng.uniform(4.0, 9.0), width)[None, :]
        ys = np.linspace(0, rng.uniform(4.0, 9.0), height)[:, None]
        vein = np.sin(xs * 1.7 + ys * 1.1 + np.sin(ys * 2.0)) * rng.uniform(5.0, 12.0)
        canvas += vein[:, :, None] + np_rng.normal(0, 3.0, (height, width, 3))
        return np.clip(canvas, 0, 255).astype(np.uint8)

    if style == "counter_dark":
        base = np.array(
            [rng.randint(42, 78), rng.randint(44, 82), rng.randint(48, 86)],
            dtype=np.float32,
        )
        canvas = np.tile(base, (height, width, 1))
        grad = np.linspace(-10.0, 10.0, height)[:, None, None]
        canvas += grad + np_rng.normal(0, 5.0, (height, width, 3))
        return np.clip(canvas, 0, 255).astype(np.uint8)

    if style == "warm_linen":
        base = np.array(
            [rng.randint(218, 244), rng.randint(210, 236), rng.randint(195, 224)],
            dtype=np.float32,
        )
        canvas = np.tile(base, (height, width, 1))
        canvas += np_rng.normal(0, 5.5, (height, width, 3))
        return np.clip(canvas, 0, 255).astype(np.uint8)

    # counter_light
    v = rng.randint(228, 248)
    canvas = np.full((height, width, 3), v, dtype=np.float32)
    grad = np.linspace(-8.0, 8.0, width)[None, :, None]
    canvas += grad + np_rng.normal(0, 3.5, (height, width, 3))
    return np.clip(canvas, 0, 255).astype(np.uint8)


def _crop_primary_instance_rgba(
    img_path: Path,
    boxes: list[tuple[int, float, float, float, float]],
    cache: dict[Path, tuple[int, np.ndarray]] | None = None,
    max_cache_items: int = 3500,
) -> tuple[int, np.ndarray] | None:
    """Trích xuất 1 đối tượng nguyên liệu RGBA sạch từ ảnh gốc + bbox YOLO (có cache tốc độ cao)."""
    if cache is not None and img_path in cache:
        return cache[img_path]
    if not boxes:
        return None
    try:
        img_rgb = load_image_rgb(img_path)
    except Exception:
        return None
    h, w = img_rgb.shape[:2]
    cid, cx, cy, bw, bh = max(boxes, key=lambda b: b[3] * b[4])
    x1 = max(0, int(round((cx - bw / 2.0) * w)))
    y1 = max(0, int(round((cy - bh / 2.0) * h)))
    x2 = min(w, int(round((cx + bw / 2.0) * w)))
    y2 = min(h, int(round((cy + bh / 2.0) * h)))
    if (x2 - x1) < 28 or (y2 - y1) < 28:
        return None

    rgba = extract_foreground_rgba(img_rgb, [x1, y1, x2, y2], feather_px=2)
    # Giới hạn cạnh tối đa 320px để tiết kiệm RAM cache và tăng tốc resize/rotate
    oh, ow = rgba.shape[:2]
    if max(oh, ow) > 320:
        s = 320.0 / float(max(oh, ow))
        rgba = np.asarray(
            Image.fromarray(rgba, mode="RGBA").resize(
                (max(24, int(round(ow * s))), max(24, int(round(oh * s)))),
                Image.Resampling.BILINEAR,
            ),
            dtype=np.uint8,
        )
    result = (cid, rgba)
    if cache is not None and len(cache) < max_cache_items:
        cache[img_path] = result
    return result


def _paste_rgba_with_bbox(
    canvas: np.ndarray,
    rgba: np.ndarray,
    x: int,
    y: int,
) -> list[int] | None:
    """Dán ảnh RGBA lên nền canvas tại (x, y) và trả về bbox chặt [x1, y1, x2, y2] của vùng alpha."""
    ch, cw = canvas.shape[:2]
    oh, ow = rgba.shape[:2]
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(cw, x + ow), min(ch, y + oh)
    if x2 <= x1 or y2 <= y1:
        return None

    ox1, oy1 = x1 - x, y1 - y
    ox2, oy2 = ox1 + (x2 - x1), oy1 + (y2 - y1)

    patch_rgb = rgba[oy1:oy2, ox1:ox2, :3].astype(np.float32)
    alpha = (rgba[oy1:oy2, ox1:ox2, 3:4].astype(np.float32)) / 255.0

    # Tính bbox chính xác của vùng vật thể thật (alpha >= 0.25)
    fg_ys, fg_xs = np.where(alpha[:, :, 0] >= 0.25)
    if fg_xs.size < 36:
        return None

    roi = canvas[y1:y2, x1:x2].astype(np.float32)
    blended = patch_rgb * alpha + roi * (1.0 - alpha)
    canvas[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)

    bx1 = x1 + int(fg_xs.min())
    by1 = y1 + int(fg_ys.min())
    bx2 = x1 + int(fg_xs.max()) + 1
    by2 = y1 + int(fg_ys.max()) + 1
    if (bx2 - bx1) < 16 or (by2 - by1) < 16:
        return None
    return [bx1, by1, bx2, by2]


def synthesize_copypaste_scene(
    pool_by_class: dict[int, list[tuple[Path, list[tuple[int, float, float, float, float]]]]],
    rng: random.Random,
    canvas_size: tuple[int, int] = (768, 768),
    min_items: int = 4,
    max_items: int = 12,
    max_iou_overlap: float = 0.14,
    rgba_cache: dict[Path, tuple[int, np.ndarray]] | None = None,
) -> tuple[np.ndarray, list[tuple[int, float, float, float, float]]]:
    """Sinh 1 ảnh bàn bếp đa nguyên liệu bằng kỹ thuật Copy-Paste có tách nền và hòa trộn ánh sáng."""
    cw, ch = canvas_size
    canvas = _generate_kitchen_background(cw, ch, rng)

    available_cids = [cid for cid, items in pool_by_class.items() if items]
    if not available_cids:
        return canvas, []

    n_target = rng.randint(min_items, min(max_items, max(min_items, len(available_cids))))
    if len(available_cids) >= n_target:
        chosen_cids = rng.sample(available_cids, n_target)
    else:
        chosen_cids = [rng.choice(available_cids) for _ in range(n_target)]

    placed_boxes: list[list[int]] = []
    yolo_labels: list[tuple[int, float, float, float, float]] = []

    # Số vật thể càng nhiều -> kích thước trung bình mỗi vật thể nhỏ lại để xếp gọn trên bàn
    size_scale = 1.0 if n_target <= 5 else (0.82 if n_target <= 8 else 0.68)

    for cid in chosen_cids:
        img_path, boxes = rng.choice(pool_by_class[cid])
        extracted = _crop_primary_instance_rgba(img_path, boxes, cache=rgba_cache)
        if extracted is None:
            continue
        inst_cid, rgba = extracted

        pil_rgba = Image.fromarray(rgba, mode="RGBA")
        if rng.random() < 0.5:
            pil_rgba = pil_rgba.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        angle = rng.uniform(-22.0, 22.0)
        if abs(angle) > 2.0:
            pil_rgba = pil_rgba.rotate(angle, expand=True, resample=Image.Resampling.BILINEAR)

        # Điều chỉnh độ sáng/tương phản nhẹ trên kênh RGB để hòa hợp ánh sáng bàn bếp
        r_ch, g_ch, b_ch, a_ch = pil_rgba.split()
        rgb_part = Image.merge("RGB", (r_ch, g_ch, b_ch))
        rgb_part = ImageEnhance.Brightness(rgb_part).enhance(rng.uniform(0.88, 1.12))
        rgb_part = ImageEnhance.Contrast(rgb_part).enhance(rng.uniform(0.92, 1.10))
        pil_rgba = Image.merge("RGBA", (*rgb_part.split(), a_ch))

        # Cắt sát theo kênh alpha sau khi xoay
        alpha_bbox = a_ch.getbbox()
        if alpha_bbox is None:
            continue
        pil_rgba = pil_rgba.crop(alpha_bbox)

        ow, oh = pil_rgba.size
        if ow < 16 or oh < 16:
            continue

        # Chọn kích thước đích (14% .. 36% cạnh khung hình, điều chỉnh theo mật độ)
        target_side = int(round(min(cw, ch) * rng.uniform(0.15, 0.35) * size_scale))
        scale = target_side / float(max(ow, oh))
        nw = max(36, min(int(cw * 0.45), int(round(ow * scale))))
        nh = max(36, min(int(ch * 0.45), int(round(oh * scale))))
        pil_rgba = pil_rgba.resize((nw, nh), Image.Resampling.BILINEAR)
        obj_arr = np.asarray(pil_rgba, dtype=np.uint8)

        # Thử tối đa 28 vị trí để tránh chồng lấn quá mức
        best_pos: tuple[int, int] | None = None
        for _ in range(28):
            px = rng.randint(8, max(8, cw - nw - 8))
            py = rng.randint(8, max(8, ch - nh - 8))
            cand_box = [px, py, px + nw, py + nh]
            if all(_box_iou_xyxy(cand_box, pb) <= max_iou_overlap for pb in placed_boxes):
                best_pos = (px, py)
                break

        if best_pos is None:
            continue

        final_box = _paste_rgba_with_bbox(canvas, obj_arr, best_pos[0], best_pos[1])
        if final_box is None:
            continue

        placed_boxes.append(final_box)
        cx, cy, bw, bh = xyxy_to_yolo_tuple(final_box, cw, ch)
        yolo_labels.append((inst_cid, cx, cy, bw, bh))

    return canvas, yolo_labels


def synthesize_grid_mosaic_scene(
    pool_by_class: dict[int, list[tuple[Path, list[tuple[int, float, float, float, float]]]]],
    rng: random.Random,
    canvas_size: tuple[int, int] = (768, 768),
) -> tuple[np.ndarray, list[tuple[int, float, float, float, float]]]:
    """Sinh ảnh ghép lưới đa tỉ lệ (2x2, 3x2, 3x3, 4x3) chứa 4..12 nguyên liệu khác nhau."""
    cw, ch = canvas_size
    rows, cols = rng.choice([(2, 2), (2, 3), (3, 2), (3, 3), (3, 4), (4, 3)])
    n_cells = rows * cols
    canvas = _generate_kitchen_background(cw, ch, rng)

    available_cids = [cid for cid, items in pool_by_class.items() if items]
    if not available_cids:
        return canvas, []

    if len(available_cids) >= n_cells:
        chosen_cids = rng.sample(available_cids, n_cells)
    else:
        chosen_cids = [rng.choice(available_cids) for _ in range(n_cells)]

    cell_w = cw // cols
    cell_h = ch // rows
    yolo_labels: list[tuple[int, float, float, float, float]] = []

    for idx, cid in enumerate(chosen_cids):
        r = idx // cols
        c = idx % cols
        x0 = c * cell_w
        y0 = r * cell_h
        w_slot = cell_w if c < cols - 1 else (cw - x0)
        h_slot = cell_h if r < rows - 1 else (ch - y0)

        img_path, boxes = rng.choice(pool_by_class[cid])
        try:
            src_rgb = load_image_rgb(img_path)
        except Exception:
            continue

        sh, sw = src_rgb.shape[:2]
        # Giữ tỷ lệ khung hình (letterbox fit vào ô với padding ngẫu nhiên 2-8%)
        pad_frac = rng.uniform(0.02, 0.07)
        avail_w = max(24, int(round(w_slot * (1.0 - 2 * pad_frac))))
        avail_h = max(24, int(round(h_slot * (1.0 - 2 * pad_frac))))
        scale = min(avail_w / max(sw, 1), avail_h / max(sh, 1))
        nw = max(20, int(round(sw * scale)))
        nh = max(20, int(round(sh * scale)))

        resized = np.asarray(
            Image.fromarray(src_rgb).resize((nw, nh), Image.Resampling.BILINEAR),
            dtype=np.uint8,
        )
        flip = rng.random() < 0.5
        if flip:
            resized = np.ascontiguousarray(resized[:, ::-1, :])

        px = x0 + (w_slot - nw) // 2
        py = y0 + (h_slot - nh) // 2
        canvas[py : py + nh, px : px + nw] = resized

        for b_cid, cx, cy, bw, bh in boxes:
            if flip:
                cx = 1.0 - cx
            bx1 = px + int(round((cx - bw / 2.0) * nw))
            by1 = py + int(round((cy - bh / 2.0) * nh))
            bx2 = px + int(round((cx + bw / 2.0) * nw))
            by2 = py + int(round((cy + bh / 2.0) * nh))
            if (bx2 - bx1) < 12 or (by2 - by1) < 12:
                continue
            ncx, ncy, nbw, nbh = xyxy_to_yolo_tuple([bx1, by1, bx2, by2], cw, ch)
            yolo_labels.append((b_cid, ncx, ncy, nbw, nbh))

    return canvas, yolo_labels


def generate_multi_ingredient_for_split(
    dataset_dir: Path,
    split: str,
    num_scenes: int,
    copypaste_ratio: float = 0.65,
    canvas_size: tuple[int, int] = (768, 768),
    seed: int = 42,
) -> dict[str, Any]:
    """Sinh `num_scenes` ảnh đa nguyên liệu cho 1 split (train/val/test) từ chính ảnh gốc của split đó."""
    if num_scenes <= 0:
        return {"split": split, "created": 0, "total_boxes": 0}

    img_dir = dataset_dir / "images" / split
    lbl_dir = dataset_dir / "labels" / split
    if not img_dir.exists() or not lbl_dir.exists():
        raise FileNotFoundError(f"Không tìm thấy split '{split}' tại {dataset_dir}")

    # Xóa cảnh ghép cũ của split nếu chạy lại để tránh cộng dồn
    for old_img in img_dir.glob("multi_*"):
        old_img.unlink(missing_ok=True)
    for old_lbl in lbl_dir.glob("multi_*"):
        old_lbl.unlink(missing_ok=True)

    # Thu thập nguồn ảnh gốc (loại trừ ảnh __aug_ và multi_)
    pool_by_class: dict[int, list[tuple[Path, list[tuple[int, float, float, float, float]]]]] = {}
    for img_path in sorted(img_dir.iterdir()):
        if (
            not img_path.is_file()
            or img_path.suffix.lower() not in IMAGE_EXTS
            or "__aug_" in img_path.stem
            or img_path.stem.startswith("multi_")
        ):
            continue
        boxes = _parse_yolo_txt(lbl_dir / f"{img_path.stem}.txt")
        if not boxes:
            continue
        primary_cid = boxes[0][0]
        pool_by_class.setdefault(primary_cid, []).append((img_path, boxes))

    if len(pool_by_class) < 2:
        return {"split": split, "created": 0, "total_boxes": 0, "reason": "need_at_least_2_classes"}

    rng = random.Random(seed + hash(split) % 10000)
    created = 0
    total_boxes = 0
    n_copypaste = int(round(num_scenes * copypaste_ratio))
    rgba_cache: dict[Path, tuple[int, np.ndarray]] = {}

    for idx in range(1, num_scenes + 1):
        if idx <= n_copypaste:
            scene_rgb, labels = synthesize_copypaste_scene(
                pool_by_class,
                rng=rng,
                canvas_size=canvas_size,
                min_items=4,
                max_items=12,
                rgba_cache=rgba_cache,
            )
            tag = "cp"
        else:
            scene_rgb, labels = synthesize_grid_mosaic_scene(
                pool_by_class,
                rng=rng,
                canvas_size=canvas_size,
            )
            tag = "grid"

        if len(labels) < 2:
            continue

        stem = f"multi_{split}_{tag}_{idx:05d}"
        Image.fromarray(scene_rgb).save(img_dir / f"{stem}.jpg", format="JPEG", quality=92)
        lbl_lines = [
            f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"
            for cid, cx, cy, bw, bh in labels
        ]
        (lbl_dir / f"{stem}.txt").write_text("\n".join(lbl_lines) + "\n", encoding="utf-8")
        created += 1
        total_boxes += len(labels)

    return {
        "split": split,
        "created": created,
        "total_boxes": total_boxes,
        "avg_objects_per_scene": round(total_boxes / max(created, 1), 2),
        "source_classes": len(pool_by_class),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sinh ảnh ghép đa nguyên liệu (3-12 nguyên liệu/ảnh) chống rò rỉ dữ liệu"
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=PROJECT_ROOT / "dataset" / "processed",
    )
    parser.add_argument("--train-scenes", type=int, default=1200)
    parser.add_argument("--val-scenes", type=int, default=150)
    parser.add_argument("--test-scenes", type=int, default=120)
    parser.add_argument("--copypaste-ratio", type=float, default=0.65)
    parser.add_argument("--canvas-size", type=int, default=768)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    size = (args.canvas_size, args.canvas_size)
    summary = {
        "train": generate_multi_ingredient_for_split(
            args.dataset_dir, "train", args.train_scenes, args.copypaste_ratio, size, args.seed
        ),
        "val": generate_multi_ingredient_for_split(
            args.dataset_dir, "val", args.val_scenes, args.copypaste_ratio, size, args.seed + 1
        ),
        "test": generate_multi_ingredient_for_split(
            args.dataset_dir, "test", args.test_scenes, args.copypaste_ratio, size, args.seed + 2
        ),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
