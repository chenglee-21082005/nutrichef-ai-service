"""Trực quan hóa kết quả nhận diện với nhãn tiếng Việt UTF-8 (Pillow) và ảnh từng bước Xử lý ảnh."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

TYPE_COLORS: dict[str, tuple[int, int, int]] = {
    "MEAT": (220, 53, 69),
    "VEGETABLE": (40, 167, 69),
    "FRUIT": (253, 126, 20),
    "SPICE": (111, 66, 193),
    "STARCH": (255, 193, 7),
    "OTHER": (23, 162, 184),
}

STEP_TITLES_VI: dict[str, str] = {
    "01_original": "1. Ảnh gốc",
    "02_white_balance": "2. Cân bằng trắng (Gray-World)",
    "03_clahe_lab": "3. Tăng tương phản CLAHE (LAB)",
    "04_denoised": "4. Lọc nhiễu (Bilateral)",
    "05_canny_edges": "5. Phát hiện biên Canny",
    "06_hsv_mask": "6. Phân đoạn HSV + Hình thái học",
    "07_roi_contours": "7. Đường bao ứng viên ROI",
    "08_detection_result": "8. Kết quả nhận diện (.pt)",
    "09_ch3_histogram_cdf": "Ch.3: Histogram & CDF (Trước/Sau)",
    "10_ch4_edges_otsu": "Ch.4: So sánh Biên & Otsu",
    "11_ch5_contour_convex_hull": "Ch.5: Contour & Convex Hull",
}


def _load_vietnamese_font(size: int = 18) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    """Tìm font hệ thống hỗ trợ đầy đủ dấu tiếng Việt."""
    candidate_paths = [
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\tahoma.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]
    for font_path in candidate_paths:
        if Path(font_path).exists():
            try:
                return ImageFont.truetype(font_path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def _rects_overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    return not (a[2] <= b[0] or a[0] >= b[2] or a[3] <= b[1] or a[1] >= b[3])


def _place_non_overlapping_label(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    box_w: int,
    box_h: int,
    img_w: int,
    img_h: int,
    placed: list[tuple[int, int, int, int]],
) -> tuple[int, int, int, int]:
    """Tìm vị trí đặt nhãn chữ không bị chồng đè khi ảnh có nhiều nguyên liệu."""
    lx1_base = max(0, min(img_w - box_w, x1))
    candidates = [
        (lx1_base, max(0, y1 - box_h)),                  # Phía trên khung
        (lx1_base, min(img_h - box_h, y1 + 2)),          # Góc trong phía trên khung
        (lx1_base, min(img_h - box_h, y2 + 2)),          # Ngay dưới khung
        (max(0, min(img_w - box_w, x2 - box_w)), max(0, y1 - box_h)),  # Góc trên phải
        (lx1_base, max(0, min(img_h - box_h, (y1 + y2 - box_h) // 2))), # Giữa khung
    ]

    for cx, cy in candidates:
        rect = (cx, cy, min(img_w, cx + box_w), min(img_h, cy + box_h))
        if not any(_rects_overlap(rect, p) for p in placed):
            return rect

    # Nếu vẫn chạm khi ảnh rất dày đặc, dịch nhẹ theo trục Y để tách nhãn
    base_x, base_y = candidates[0]
    step = box_h + 2
    for offset in range(1, 8):
        for dy in (offset * step, -offset * step):
            ny = max(0, min(img_h - box_h, base_y + dy))
            rect = (base_x, ny, min(img_w, base_x + box_w), min(img_h, ny + box_h))
            if not any(_rects_overlap(rect, p) for p in placed):
                return rect

    return (base_x, base_y, min(img_w, base_x + box_w), min(img_h, base_y + box_h))


def draw_vietnamese_detections(
    image_rgb: np.ndarray,
    detections: list[dict[str, Any]],
) -> np.ndarray:
    """Vẽ bounding box và nhãn tiếng Việt có dấu chống chồng đè (hỗ trợ ảnh nhiều nguyên liệu)."""
    canvas = Image.fromarray(image_rgb.copy())
    draw = ImageDraw.Draw(canvas)
    h, w = image_rgb.shape[:2]
    dense = len(detections) >= 6
    font_size = max(13 if dense else 16, min(22 if dense else 28, int(min(h, w) * (0.024 if dense else 0.032))))
    font = _load_vietnamese_font(size=font_size)
    stroke_w = max(2, min(4 if dense else 5, int(min(h, w) * 0.0038)))

    # 1. Vẽ toàn bộ khung hình chữ nhật trước để nhãn chữ nổi rõ phía trên
    valid_dets: list[tuple[dict[str, Any], tuple[int, int, int, int], tuple[int, int, int]]] = []
    for det in detections:
        bbox = det.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        x1, y1, x2, y2 = [int(v) for v in bbox]
        ing_type = str(det.get("type") or "OTHER").upper()
        color = TYPE_COLORS.get(ing_type, (37, 99, 235))
        draw.rectangle([(x1, y1), (x2, y2)], outline=color, width=stroke_w)
        valid_dets.append((det, (x1, y1, x2, y2), color))

    # 2. Vẽ nhãn tiếng Việt với thuật toán tránh chồng đè
    placed_rects: list[tuple[int, int, int, int]] = []
    for det, (x1, y1, x2, y2), color in valid_dets:
        label_vi = str(det.get("label_vi") or "Nguyên liệu")
        conf = float(det.get("confidence", 0.0))
        caption = f"{label_vi} {conf * 100:.0f}%"
        text_bbox = draw.textbbox((0, 0), caption, font=font)
        tw = text_bbox[2] - text_bbox[0]
        th = text_bbox[3] - text_bbox[1]
        pad_x, pad_y = 5, 3
        lbl_w = min(w, tw + 2 * pad_x)
        lbl_h = min(h, th + 2 * pad_y)

        rect = _place_non_overlapping_label(x1, y1, x2, y2, lbl_w, lbl_h, w, h, placed_rects)
        placed_rects.append(rect)
        draw.rectangle([(rect[0], rect[1]), (rect[2], rect[3])], fill=color)
        draw.text((rect[0] + pad_x, rect[1] + pad_y - 1), caption, fill=(255, 255, 255), font=font)

    return np.asarray(canvas, dtype=np.uint8)


def render_step_montage(
    steps: dict[str, np.ndarray],
    cell_size: tuple[int, int] = (360, 270),
    cols: int = 4,
) -> np.ndarray:
    """Ghép các bước xử lý ảnh thành lưới tổng hợp phục vụ báo cáo & demo."""
    if not steps:
        return np.zeros((cell_size[1], cell_size[0], 3), dtype=np.uint8)

    items = list(steps.items())
    rows = (len(items) + cols - 1) // cols
    cell_w, cell_h = cell_size
    header_h = 34

    montage = Image.new("RGB", (cols * cell_w, rows * (cell_h + header_h)), (24, 24, 27))
    draw = ImageDraw.Draw(montage)
    font = _load_vietnamese_font(size=15)

    for idx, (key, arr) in enumerate(items):
        r = idx // cols
        c = idx % cols
        x0 = c * cell_w
        y0 = r * (cell_h + header_h)

        title = STEP_TITLES_VI.get(key, key)
        draw.text((x0 + 8, y0 + 8), title, fill=(244, 244, 245), font=font)

        tile_img = Image.fromarray(arr.astype(np.uint8))
        tile_img.thumbnail((cell_w - 8, cell_h - 8))
        paste_x = x0 + (cell_w - tile_img.width) // 2
        paste_y = y0 + header_h + (cell_h - tile_img.height) // 2
        montage.paste(tile_img, (paste_x, paste_y))

    return np.asarray(montage, dtype=np.uint8)


def _draw_single_hist_cdf_panel(
    draw: ImageDraw.ImageDraw,
    x0: int,
    y0: int,
    panel_w: int,
    panel_h: int,
    title: str,
    hist_data: dict[str, Any],
    bar_color: tuple[int, int, int],
    font_title: ImageFont.ImageFont | ImageFont.FreeTypeFont,
    font_small: ImageFont.ImageFont | ImageFont.FreeTypeFont,
) -> None:
    """Vẽ 1 biểu đồ Histogram (cột) + CDF chuẩn hóa (đường vàng) bằng Pillow."""
    draw.rectangle([(x0, y0), (x0 + panel_w, y0 + panel_h)], fill=(24, 24, 30), outline=(63, 63, 70), width=1)
    draw.text((x0 + 12, y0 + 10), title, fill=(244, 244, 245), font=font_title)

    stats_txt = (
        f"Mean={hist_data.get('mean', 0):.1f} | Std={hist_data.get('std', 0):.1f} | "
        f"P5-P95=[{hist_data.get('p5', 0):.0f}, {hist_data.get('p95', 0):.0f}] "
        f"(DR={hist_data.get('dynamic_range', 0):.1f})"
    )
    draw.text((x0 + 12, y0 + 34), stats_txt, fill=(161, 161, 170), font=font_small)

    plot_x1 = x0 + 46
    plot_y1 = y0 + 62
    plot_x2 = x0 + panel_w - 22
    plot_y2 = y0 + panel_h - 32
    plot_w = max(1, plot_x2 - plot_x1)
    plot_h = max(1, plot_y2 - plot_y1)

    draw.rectangle([(plot_x1, plot_y1), (plot_x2, plot_y2)], fill=(15, 15, 20), outline=(82, 82, 91), width=1)

    # Lưới ngang 25% / 50% / 75%
    for frac in (0.25, 0.5, 0.75):
        gy = int(round(plot_y2 - frac * plot_h))
        draw.line([(plot_x1, gy), (plot_x2, gy)], fill=(39, 39, 46), width=1)

    hist = hist_data.get("histogram") or [0] * 256
    cdf = hist_data.get("cdf_normalized") or [0.0] * 256
    max_h = max(max(hist), 1)

    # Cột Histogram
    for b in range(256):
        bx = plot_x1 + int(round((b / 255.0) * (plot_w - 1)))
        bh = int(round((hist[b] / float(max_h)) * (plot_h - 4)))
        if bh > 0:
            draw.line([(bx, plot_y2 - 1), (bx, plot_y2 - 1 - bh)], fill=bar_color, width=max(1, plot_w // 256 + 1))

    # Đường CDF chuẩn hóa (0..1)
    cdf_pts: list[tuple[int, int]] = []
    for b in range(256):
        cx = plot_x1 + int(round((b / 255.0) * (plot_w - 1)))
        cy = plot_y2 - 1 - int(round(float(cdf[b]) * (plot_h - 4)))
        cdf_pts.append((cx, cy))
    if len(cdf_pts) >= 2:
        draw.line(cdf_pts, fill=(250, 204, 21), width=2)

    # Nhãn trục X (0, 64, 128, 192, 255) và chú thích
    for tick in (0, 64, 128, 192, 255):
        tx = plot_x1 + int(round((tick / 255.0) * (plot_w - 1)))
        draw.text((tx - 8, plot_y2 + 6), str(tick), fill=(161, 161, 170), font=font_small)

    draw.text((x0 + 8, plot_y1), "1.0", fill=(250, 204, 21), font=font_small)
    draw.text((x0 + 8, plot_y2 - 14), "0.0", fill=(250, 204, 21), font=font_small)


def render_histogram_cdf_comparison(
    original_rgb: np.ndarray,
    enhanced_rgb: np.ndarray,
    hist_before: dict[str, Any],
    hist_after: dict[str, Any],
) -> np.ndarray:
    """Chương 3: Xuất hình ghép Ảnh + Biểu đồ Histogram & CDF trước và sau cân bằng sáng."""
    canvas_w, canvas_h = 1120, 620
    canvas = Image.new("RGB", (canvas_w, canvas_h), (15, 15, 20))
    draw = ImageDraw.Draw(canvas)
    font_h1 = _load_vietnamese_font(size=20)
    font_title = _load_vietnamese_font(size=15)
    font_small = _load_vietnamese_font(size=12)

    draw.text(
        (20, 14),
        "Chương 3: Biểu đồ Lược đồ xám (Histogram) & Hàm tích lũy CDF trước / sau cân bằng",
        fill=(255, 255, 255),
        font=font_h1,
    )
    draw.text(
        (20, 42),
        "Cột xanh/lục: Phân bố mức xám (0-255)   |   Đường vàng: Đường phân phối tích lũy CDF (0.0 - 1.0)",
        fill=(250, 204, 21),
        font=font_small,
    )

    # Hàng trên: 2 ảnh thu nhỏ Trước & Sau
    thumb_w, thumb_h = 520, 220
    for idx, (arr, lbl, x_pos) in enumerate(
        [
            (original_rgb, "Ảnh gốc (Trước cân bằng)", 20),
            (enhanced_rgb, "Ảnh sau xử lý (Gamma + WB + CLAHE)", 580),
        ]
    ):
        draw.rectangle([(x_pos, 68), (x_pos + thumb_w, 68 + thumb_h)], fill=(24, 24, 30), outline=(63, 63, 70))
        draw.text((x_pos + 10, 74), lbl, fill=(228, 228, 231), font=font_title)
        t_img = Image.fromarray(arr.astype(np.uint8))
        t_img.thumbnail((thumb_w - 16, thumb_h - 38))
        px = x_pos + (thumb_w - t_img.width) // 2
        py = 98 + (thumb_h - 36 - t_img.height) // 2
        canvas.paste(t_img, (px, py))

    # Hàng dưới: 2 biểu đồ Histogram + CDF
    _draw_single_hist_cdf_panel(
        draw, 20, 304, 520, 296, "Histogram + CDF (TRƯỚC cân bằng)", hist_before, (59, 130, 246), font_title, font_small
    )
    _draw_single_hist_cdf_panel(
        draw, 580, 304, 520, 296, "Histogram + CDF (SAU cân bằng)", hist_after, (34, 197, 94), font_title, font_small
    )

    return np.asarray(canvas, dtype=np.uint8)


def render_edge_comparison_grid(
    edge_maps: dict[str, np.ndarray],
    edge_metrics: dict[str, Any],
    cell_size: tuple[int, int] = (360, 250),
) -> np.ndarray:
    """Chương 4: Ghép bảng so sánh 6 phương pháp Prewitt / Sobel / Scharr / Laplacian / Canny / Otsu."""
    densities = edge_metrics.get("edge_density_percent", {})
    otsu_t = edge_metrics.get("otsu_threshold", 0)
    ordered_specs = [
        ("prewitt", f"1. Prewitt (biên {densities.get('prewitt', 0)}%)"),
        ("sobel", f"2. Sobel (biên {densities.get('sobel', 0)}%)"),
        ("scharr", f"3. Scharr (biên {densities.get('scharr', 0)}%)"),
        ("laplacian", f"4. Laplacian (biên {densities.get('laplacian', 0)}%)"),
        ("canny", f"5. Canny (biên {densities.get('canny', 0)}%)"),
        ("otsu", f"6. Ngưỡng Otsu (T={otsu_t}, FG {densities.get('otsu_foreground', 0)}%)"),
    ]

    cols, rows = 3, 2
    cell_w, cell_h = cell_size
    top_banner = 52
    header_h = 34
    canvas_w = cols * cell_w + 24
    canvas_h = top_banner + rows * (cell_h + header_h) + 16

    canvas = Image.new("RGB", (canvas_w, canvas_h), (15, 15, 20))
    draw = ImageDraw.Draw(canvas)
    font_h1 = _load_vietnamese_font(size=19)
    font_title = _load_vietnamese_font(size=14)

    draw.text(
        (16, 14),
        "Chương 4: So sánh các toán tử phát hiện biên (Prewitt, Sobel, Scharr, Laplacian, Canny) & Otsu",
        fill=(255, 255, 255),
        font=font_h1,
    )

    for idx, (key, title) in enumerate(ordered_specs):
        arr = edge_maps.get(key)
        if arr is None:
            continue
        r = idx // cols
        c = idx % cols
        x0 = 12 + c * cell_w
        y0 = top_banner + r * (cell_h + header_h)

        draw.rectangle([(x0 + 4, y0), (x0 + cell_w - 4, y0 + cell_h + header_h - 6)], fill=(24, 24, 30), outline=(63, 63, 70))
        draw.text((x0 + 12, y0 + 8), title, fill=(244, 244, 245), font=font_title)

        tile = Image.fromarray(arr.astype(np.uint8))
        tile.thumbnail((cell_w - 18, cell_h - 14))
        px = x0 + (cell_w - tile.width) // 2
        py = y0 + header_h + (cell_h - 10 - tile.height) // 2
        canvas.paste(tile, (px, py))

    return np.asarray(canvas, dtype=np.uint8)


def draw_contours_and_convex_hull(
    image_rgb: np.ndarray,
    contour_items: list[dict[str, Any]],
) -> np.ndarray:
    """Chương 5: Vẽ Đường bao (Contour - xanh lá), Bao lồi (Convex Hull - cam) và bảng Diện tích / Chu vi."""
    annotated = image_rgb.copy()
    h, w = annotated.shape[:2]

    try:
        import cv2  # type: ignore

        for item in contour_items:
            cnt = item.get("contour")
            hull = item.get("hull")
            if cnt is not None:
                cv2.drawContours(annotated, [cnt], -1, (34, 197, 94), 2)
            if hull is not None:
                cv2.drawContours(annotated, [hull], -1, (249, 115, 22), 2)
    except ImportError:
        pass

    base_img = Image.fromarray(annotated)
    draw_img = ImageDraw.Draw(base_img)
    font_lbl = _load_vietnamese_font(size=max(13, min(20, int(min(h, w) * 0.028))))
    for item in contour_items:
        x1, y1, x2, y2 = item["bbox"]
        idx = item.get("index", 1)
        draw_img.rectangle([(x1, y1), (x2, y2)], outline=(56, 189, 248), width=1)
        tag = f"#{idx} S={item['area_px']:.0f}px² P={item['perimeter_px']:.0f}px"
        tb = draw_img.textbbox((0, 0), tag, font=font_lbl)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        ly1 = max(0, y1 - th - 6)
        draw_img.rectangle([(x1, ly1), (min(w, x1 + tw + 10), ly1 + th + 6)], fill=(15, 23, 42))
        draw_img.text((x1 + 5, ly1 + 2), tag, fill=(255, 255, 255), font=font_lbl)

    # Thêm dải bảng thống kê phía dưới phục vụ báo cáo Chương 5
    shown = contour_items[:6]
    row_h = 24
    footer_h = 74 + max(1, len(shown)) * row_h
    canvas_w = max(w, 720)
    canvas = Image.new("RGB", (canvas_w, h + footer_h), (15, 15, 20))
    paste_x = (canvas_w - w) // 2
    canvas.paste(base_img, (paste_x, 0))

    draw = ImageDraw.Draw(canvas)
    font_h2 = _load_vietnamese_font(size=15)
    font_row = _load_vietnamese_font(size=13)
    y_top = h + 10
    draw.text(
        (16, y_top),
        "Chương 5: Đường bao (Xanh lá: Contour) + Bao lồi (Cam: Convex Hull) & Thống kê hình học",
        fill=(255, 255, 255),
        font=font_h2,
    )
    draw.text(
        (16, y_top + 26),
        "ID  |  Diện tích (contourArea)  |  Chu vi (arcLength)  |  Diện tích bao lồi  |  Độ đặc (Solidity)",
        fill=(148, 163, 184),
        font=font_row,
    )

    if not shown:
        draw.text((16, y_top + 52), "Không phát hiện đường bao ROI nổi bật (ảnh phủ kín khung hình).", fill=(203, 213, 225), font=font_row)
    else:
        for i, item in enumerate(shown):
            ry = y_top + 52 + i * row_h
            line = (
                f"#{item['index']:02d} |  "
                f"{item['area_px']:10.1f} px² ({item['area_ratio']*100:4.1f}%)  |  "
                f"{item['perimeter_px']:8.1f} px  |  "
                f"{item['hull_area_px']:10.1f} px²  |  "
                f"{item['solidity']:.3f}"
            )
            draw.text((16, ry), line, fill=(226, 232, 240), font=font_row)

    return np.asarray(canvas, dtype=np.uint8)


def save_pipeline_artifacts(
    output_dir: str | Path,
    steps: dict[str, np.ndarray],
    annotated_rgb: np.ndarray | None = None,
) -> dict[str, str]:
    """Lưu các ảnh trung gian, ảnh kết quả và ảnh tổng hợp vào output_dir."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    all_steps = dict(steps)
    if annotated_rgb is not None:
        all_steps["08_detection_result"] = annotated_rgb

    saved_files: dict[str, str] = {}
    for key, arr in all_steps.items():
        file_name = f"{key}.jpg"
        dest = out_path / file_name
        Image.fromarray(arr.astype(np.uint8)).save(dest, format="JPEG", quality=92)
        saved_files[key] = file_name

    montage = render_step_montage(all_steps)
    montage_name = "pipeline_montage.jpg"
    Image.fromarray(montage).save(out_path / montage_name, format="JPEG", quality=92)
    saved_files["montage"] = montage_name

    return saved_files
