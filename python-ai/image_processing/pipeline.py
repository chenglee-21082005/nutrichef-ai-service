"""Pipeline tiền xử lý ảnh thích nghi cho môn Nhập môn Xử lý ảnh.

Bao gồm các bước kinh điển kết hợp đánh giá chất lượng ảnh đầu vào để tăng khả năng nhận diện:
1. Đọc ảnh & chuẩn hóa hướng EXIF (Pillow).
2. Đánh giá chất lượng ảnh (độ sáng, độ tương phản, độ sắc nét Laplacian variance).
3. Hiệu chỉnh Gamma thích nghi (Adaptive Gamma) cho ảnh tối / dư sáng.
4. Cân bằng trắng Gray-World (hiệu chỉnh ánh sáng bếp ám vàng/xanh).
5. Tăng cường tương phản cục bộ CLAHE trên kênh L (không gian màu CIE LAB).
6. Khử nhiễu bảo toàn biên (Bilateral / Gaussian / Median Filter) + làm nét Unsharp Masking khi ảnh mờ.
7. Phát hiện biên Canny & phân đoạn vùng nguyên liệu theo không gian màu HSV + Hình thái học (Morphology).
8. Trích xuất đường bao (Contours / ROI) & cắt vùng ROI có đệm biên để phóng to nhận diện chi tiết nhỏ.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

try:
    import cv2  # type: ignore

    HAS_CV2 = True
except ImportError:
    cv2 = None  # type: ignore
    HAS_CV2 = False


@dataclass
class PreprocessConfig:
    """Cấu hình tham số cho các bước xử lý ảnh."""

    target_size: tuple[int, int] = (640, 640)
    enable_adaptive_gamma: bool = True
    enable_white_balance: bool = True
    enable_clahe: bool = True
    clahe_clip_limit: float = 2.0
    clahe_tile_grid: tuple[int, int] = (8, 8)
    denoise_method: str = "bilateral"  # "bilateral" | "gaussian" | "median" | "none"
    enable_adaptive_sharpen: bool = True
    sharpen_laplacian_threshold: float = 140.0
    sharpen_amount: float = 0.5
    canny_low: int = 50
    canny_high: int = 150
    min_roi_area_ratio: float = 0.015


@dataclass
class PreprocessResult:
    """Kết quả đầu ra của pipeline tiền xử lý ảnh."""

    original_rgb: np.ndarray
    enhanced_rgb: np.ndarray
    steps: dict[str, np.ndarray] = field(default_factory=dict)
    roi_boxes: list[list[int]] = field(default_factory=list)
    applied_steps: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)


def load_image_rgb(image_path: str | Path) -> np.ndarray:
    """Đọc ảnh và tự động xoay đúng chiều theo EXIF, trả về mảng RGB uint8."""
    with Image.open(image_path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        return np.asarray(img, dtype=np.uint8)


def letterbox_resize(
    image_rgb: np.ndarray,
    target_size: tuple[int, int] = (640, 640),
    pad_color: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Thay đổi kích thước giữ nguyên tỷ lệ khung hình (letterbox padding)."""
    h, w = image_rgb.shape[:2]
    target_w, target_h = target_size
    scale = min(target_w / max(w, 1), target_h / max(h, 1))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    if HAS_CV2:
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        resized = cv2.resize(image_rgb, (new_w, new_h), interpolation=interp)
    else:
        pil_img = Image.fromarray(image_rgb)
        resample = Image.Resampling.BILINEAR if hasattr(Image, "Resampling") else Image.BILINEAR
        resized = np.asarray(pil_img.resize((new_w, new_h), resample=resample), dtype=np.uint8)

    canvas = np.full((target_h, target_w, 3), pad_color, dtype=np.uint8)
    pad_x = (target_w - new_w) // 2
    pad_y = (target_h - new_h) // 2
    canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized
    return canvas, scale, (pad_x, pad_y)


def assess_image_quality(image_rgb: np.ndarray) -> dict[str, float]:
    """Đo các chỉ số chất lượng ảnh: độ sáng trung bình, độ tương phản và độ nét (Laplacian)."""
    gray = (
        0.299 * image_rgb[:, :, 0]
        + 0.587 * image_rgb[:, :, 1]
        + 0.114 * image_rgb[:, :, 2]
    ).astype(np.float32)

    brightness_mean = float(gray.mean())
    contrast_std = float(gray.std())

    if HAS_CV2:
        lap = cv2.Laplacian(gray, cv2.CV_32F)
        sharpness = float(lap.var())
    else:
        from scipy.ndimage import laplace

        lap = laplace(gray)
        sharpness = float(lap.var())

    return {
        "brightness_mean": round(brightness_mean, 2),
        "contrast_std": round(contrast_std, 2),
        "sharpness_laplacian": round(sharpness, 2),
    }


def adaptive_gamma_correction(
    image_rgb: np.ndarray,
    brightness_mean: float | None = None,
) -> tuple[np.ndarray, float]:
    """Hiệu chỉnh Gamma thích nghi khi ảnh quá tối (<95) hoặc dư sáng (>195)."""
    if brightness_mean is None:
        brightness_mean = assess_image_quality(image_rgb)["brightness_mean"]

    if brightness_mean < 95.0:
        gamma = 0.72
    elif brightness_mean > 195.0:
        gamma = 1.18
    else:
        return image_rgb.copy(), 1.0

    lut = np.array(
        [((i / 255.0) ** gamma) * 255.0 for i in range(256)],
        dtype=np.float32,
    )
    lut_u8 = np.clip(lut, 0, 255).astype(np.uint8)
    return lut_u8[image_rgb], gamma


def unsharp_mask_sharpen(image_rgb: np.ndarray, amount: float = 0.5) -> np.ndarray:
    """Làm nét biên cạnh nguyên liệu bằng kỹ thuật Unsharp Masking."""
    if HAS_CV2:
        blurred = cv2.GaussianBlur(image_rgb, (0, 0), sigmaX=1.2)
        sharpened = cv2.addWeighted(image_rgb, 1.0 + amount, blurred, -amount, 0)
        return np.clip(sharpened, 0, 255).astype(np.uint8)

    from scipy.ndimage import gaussian_filter

    img_f = image_rgb.astype(np.float32)
    blurred = gaussian_filter(img_f, sigma=(1.2, 1.2, 0))
    sharpened = img_f + amount * (img_f - blurred)
    return np.clip(sharpened, 0, 255).astype(np.uint8)


def gray_world_white_balance(image_rgb: np.ndarray) -> np.ndarray:
    """Cân bằng trắng theo giả thuyết Gray-World."""
    img_float = image_rgb.astype(np.float32)
    channel_means = img_float.mean(axis=(0, 1))
    gray_mean = float(channel_means.mean())
    if gray_mean < 1e-6:
        return image_rgb.copy()

    gains = gray_mean / np.maximum(channel_means, 1.0)
    gains = np.clip(gains, 0.7, 1.45)
    balanced = np.clip(img_float * gains[None, None, :], 0, 255).astype(np.uint8)
    return balanced


def apply_clahe_lab(
    image_rgb: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Tăng cường độ tương phản cục bộ CLAHE trên kênh L của không gian màu LAB."""
    if HAS_CV2:
        lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
        l_eq = clahe.apply(l_ch)
        merged = cv2.merge((l_eq, a_ch, b_ch))
        return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)

    img_f = image_rgb.astype(np.float32)
    lum = 0.299 * img_f[:, :, 0] + 0.587 * img_f[:, :, 1] + 0.114 * img_f[:, :, 2]
    lum_u8 = np.clip(lum, 0, 255).astype(np.uint8)
    hist, _ = np.histogram(lum_u8.flatten(), bins=256, range=(0, 256))
    clip_val = max(1, int(clip_limit * lum_u8.size / 256))
    excess = np.maximum(hist - clip_val, 0).sum()
    clipped = np.minimum(hist, clip_val) + excess // 256
    cdf = clipped.cumsum().astype(np.float32)
    cdf_norm = 255.0 * (cdf - cdf.min()) / max(float(cdf.max() - cdf.min()), 1.0)
    lum_eq = cdf_norm[lum_u8]
    ratio = np.clip(lum_eq / np.maximum(lum, 1.0), 0.5, 2.0)
    return np.clip(img_f * ratio[:, :, None], 0, 255).astype(np.uint8)


def denoise_image(image_rgb: np.ndarray, method: str = "bilateral") -> np.ndarray:
    """Khử nhiễu ảnh với lựa chọn Bilateral (giữ biên), Gaussian hoặc Median."""
    normalized_method = (method or "bilateral").strip().lower()
    if normalized_method == "none":
        return image_rgb.copy()

    if HAS_CV2:
        if normalized_method == "gaussian":
            return cv2.GaussianBlur(image_rgb, (5, 5), sigmaX=1.0)
        if normalized_method == "median":
            return cv2.medianBlur(image_rgb, 5)
        return cv2.bilateralFilter(image_rgb, d=7, sigmaColor=50, sigmaSpace=50)

    from scipy.ndimage import gaussian_filter, median_filter

    if normalized_method == "median":
        return median_filter(image_rgb, size=(3, 3, 1)).astype(np.uint8)
    return np.clip(gaussian_filter(image_rgb, sigma=(0.8, 0.8, 0)), 0, 255).astype(np.uint8)


def detect_edges_canny(
    image_rgb: np.ndarray,
    low_thresh: int = 50,
    high_thresh: int = 150,
) -> np.ndarray:
    """Phát hiện biên bằng thuật toán Canny trên ảnh mức xám."""
    if HAS_CV2:
        gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 1.2)
        return cv2.Canny(blurred, low_thresh, high_thresh)

    from scipy.ndimage import sobel

    gray = (
        0.299 * image_rgb[:, :, 0]
        + 0.587 * image_rgb[:, :, 1]
        + 0.114 * image_rgb[:, :, 2]
    ).astype(np.float32)
    gx = sobel(gray, axis=1)
    gy = sobel(gray, axis=0)
    mag = np.hypot(gx, gy)
    mag = (255.0 * mag / max(float(mag.max()), 1.0)).astype(np.uint8)
    return np.where(mag >= low_thresh, 255, 0).astype(np.uint8)


def _rgb_to_hsv_numpy(image_rgb: np.ndarray) -> np.ndarray:
    """Chuyển đổi RGB uint8 sang HSV theo thang OpenCV (H: 0..179, S: 0..255, V: 0..255)."""
    if HAS_CV2:
        return cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)

    arr = image_rgb.astype(np.float32) / 255.0
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin

    h = np.zeros_like(cmax)
    mask = delta > 1e-6
    r_mask = mask & (cmax == r)
    g_mask = mask & (cmax == g)
    b_mask = mask & (cmax == b)

    h[r_mask] = ((g[r_mask] - b[r_mask]) / delta[r_mask]) % 6.0
    h[g_mask] = ((b[g_mask] - r[g_mask]) / delta[g_mask]) + 2.0
    h[b_mask] = ((r[b_mask] - g[b_mask]) / delta[b_mask]) + 4.0

    h_cv = np.clip((h * 30.0), 0, 179).astype(np.uint8)
    s_cv = np.where(cmax > 1e-6, (delta / np.maximum(cmax, 1e-6)) * 255.0, 0.0).astype(np.uint8)
    v_cv = np.clip(cmax * 255.0, 0, 255).astype(np.uint8)
    return np.stack([h_cv, s_cv, v_cv], axis=-1)


def segment_foreground_hsv(image_rgb: np.ndarray) -> np.ndarray:
    """Phân đoạn vùng nguyên liệu nổi bật dựa trên không gian màu HSV + hình thái học."""
    hsv = _rgb_to_hsv_numpy(image_rgb)
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]

    if HAS_CV2:
        _, otsu_sat = cv2.threshold(sat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        non_white_fg = ((sat > 35) | (val < 215)).astype(np.uint8) * 255
        mask = cv2.bitwise_and(otsu_sat, non_white_fg)
        if np.count_nonzero(mask) < 0.02 * mask.size:
            mask = non_white_fg

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        return mask

    from scipy.ndimage import binary_closing, binary_opening

    thresh = max(35, int(np.percentile(sat, 55)))
    binary = (sat > thresh) | ((val < 200) & (val > 20))
    struct = np.ones((5, 5), dtype=bool)
    cleaned = binary_opening(binary_closing(binary, structure=struct), structure=struct)
    return (cleaned.astype(np.uint8)) * 255


def rgb_to_gray(image_rgb: np.ndarray) -> np.ndarray:
    """Chuyển ảnh RGB uint8 sang ảnh mức xám uint8 (0..255)."""
    if HAS_CV2:
        return cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    gray = (
        0.299 * image_rgb[:, :, 0]
        + 0.587 * image_rgb[:, :, 1]
        + 0.114 * image_rgb[:, :, 2]
    )
    return np.clip(gray, 0, 255).astype(np.uint8)


def compute_histogram_cdf(image_rgb: np.ndarray) -> dict[str, Any]:
    """Chương 3: Tính lược đồ xám (Histogram 256 mức) và hàm phân phối tích lũy (CDF chuẩn hóa)."""
    gray = rgb_to_gray(image_rgb)
    hist, _ = np.histogram(gray.ravel(), bins=256, range=(0, 256))
    total = max(int(hist.sum()), 1)
    cdf = np.cumsum(hist).astype(np.float64) / float(total)

    p5, p95 = np.percentile(gray, [5, 95])
    return {
        "histogram": [int(v) for v in hist.tolist()],
        "cdf_normalized": [round(float(v), 5) for v in cdf.tolist()],
        "mean": round(float(gray.mean()), 2),
        "std": round(float(gray.std()), 2),
        "p5": round(float(p5), 2),
        "p95": round(float(p95), 2),
        "dynamic_range": round(float(p95 - p5), 2),
    }


def apply_histogram_equalization(image_rgb: np.ndarray) -> np.ndarray:
    """Chương 3: Cân bằng Histogram toàn cục trên kênh độ sáng (YCrCb hoặc CDF lookup)."""
    if HAS_CV2:
        ycrcb = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2YCrCb)
        ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
        return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB)

    out = np.empty_like(image_rgb)
    for c in range(3):
        ch = image_rgb[:, :, c]
        hist, _ = np.histogram(ch.ravel(), bins=256, range=(0, 256))
        cdf = np.cumsum(hist)
        cdf_min = int(cdf[cdf > 0][0]) if np.any(cdf > 0) else 0
        denom = max(int(ch.size - cdf_min), 1)
        lut = np.clip(np.round((cdf - cdf_min) * 255.0 / denom), 0, 255).astype(np.uint8)
        out[:, :, c] = lut[ch]
    return out


def _normalize_edge_map(mag: np.ndarray) -> np.ndarray:
    arr = np.abs(mag.astype(np.float32))
    max_val = float(arr.max())
    if max_val <= 1e-6:
        return np.zeros(arr.shape, dtype=np.uint8)
    return np.clip(arr * (255.0 / max_val), 0, 255).astype(np.uint8)


def _otsu_threshold_numpy(gray: np.ndarray) -> tuple[float, np.ndarray]:
    hist, _ = np.histogram(gray.ravel(), bins=256, range=(0, 256))
    total = float(gray.size)
    sum_total = float(np.dot(np.arange(256, dtype=np.float64), hist))
    sum_bg = 0.0
    w_bg = 0.0
    max_var = -1.0
    best_t = 127
    for t in range(256):
        w_bg += float(hist[t])
        if w_bg == 0:
            continue
        w_fg = total - w_bg
        if w_fg == 0:
            break
        sum_bg += t * float(hist[t])
        m_bg = sum_bg / w_bg
        m_fg = (sum_total - sum_bg) / w_fg
        var_between = w_bg * w_fg * (m_bg - m_fg) ** 2
        if var_between > max_var:
            max_var = var_between
            best_t = t
    binary = np.where(gray > best_t, 255, 0).astype(np.uint8)
    return float(best_t), binary


def compare_edge_and_threshold_operators(
    image_rgb: np.ndarray,
    canny_low: int = 50,
    canny_high: int = 150,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Chương 4: So sánh các toán tử phát hiện biên (Prewitt, Sobel, Scharr, Laplacian, Canny) và phân ngưỡng Otsu."""
    gray = rgb_to_gray(image_rgb)

    if HAS_CV2:
        blurred = cv2.GaussianBlur(gray, (5, 5), 1.0)
        # Prewitt
        kx_prewitt = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float32)
        ky_prewitt = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], dtype=np.float32)
        px = cv2.filter2D(blurred, cv2.CV_32F, kx_prewitt)
        py = cv2.filter2D(blurred, cv2.CV_32F, ky_prewitt)
        prewitt_u8 = _normalize_edge_map(np.hypot(px, py))

        # Sobel
        sx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
        sy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
        sobel_u8 = _normalize_edge_map(np.hypot(sx, sy))

        # Scharr
        scx = cv2.Scharr(blurred, cv2.CV_32F, 1, 0)
        scy = cv2.Scharr(blurred, cv2.CV_32F, 0, 1)
        scharr_u8 = _normalize_edge_map(np.hypot(scx, scy))

        # Laplacian
        lap_u8 = _normalize_edge_map(cv2.Laplacian(blurred, cv2.CV_32F, ksize=3))

        # Canny
        canny_u8 = cv2.Canny(blurred, canny_low, canny_high)

        # Otsu Thresholding
        otsu_thresh, otsu_u8 = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        from scipy.ndimage import convolve, gaussian_filter, laplace, prewitt, sobel

        blurred = gaussian_filter(gray.astype(np.float32), sigma=1.0)
        prewitt_u8 = _normalize_edge_map(np.hypot(prewitt(blurred, axis=1), prewitt(blurred, axis=0)))
        sobel_u8 = _normalize_edge_map(np.hypot(sobel(blurred, axis=1), sobel(blurred, axis=0)))
        kx_scharr = np.array([[-3, 0, 3], [-10, 0, 10], [-3, 0, 3]], dtype=np.float32)
        ky_scharr = kx_scharr.T
        scharr_u8 = _normalize_edge_map(
            np.hypot(convolve(blurred, kx_scharr), convolve(blurred, ky_scharr))
        )
        lap_u8 = _normalize_edge_map(laplace(blurred))
        canny_u8 = detect_edges_canny(image_rgb, canny_low, canny_high)
        otsu_thresh, otsu_u8 = _otsu_threshold_numpy(np.clip(blurred, 0, 255).astype(np.uint8))

    raw_maps = {
        "prewitt": prewitt_u8,
        "sobel": sobel_u8,
        "scharr": scharr_u8,
        "laplacian": lap_u8,
        "canny": canny_u8,
        "otsu": otsu_u8,
    }
    rgb_maps = {k: np.stack([v, v, v], axis=-1) for k, v in raw_maps.items()}

    total_px = float(max(gray.size, 1))
    metrics = {
        "otsu_threshold": round(float(otsu_thresh), 2),
        "edge_density_percent": {
            "prewitt": round(float(np.count_nonzero(prewitt_u8 >= 40)) * 100.0 / total_px, 2),
            "sobel": round(float(np.count_nonzero(sobel_u8 >= 40)) * 100.0 / total_px, 2),
            "scharr": round(float(np.count_nonzero(scharr_u8 >= 40)) * 100.0 / total_px, 2),
            "laplacian": round(float(np.count_nonzero(lap_u8 >= 35)) * 100.0 / total_px, 2),
            "canny": round(float(np.count_nonzero(canny_u8 > 0)) * 100.0 / total_px, 2),
            "otsu_foreground": round(float(np.count_nonzero(otsu_u8 > 0)) * 100.0 / total_px, 2),
        },
    }
    return rgb_maps, metrics


def analyze_contours_and_convex_hull(
    mask: np.ndarray,
    min_area_ratio: float = 0.015,
    max_rois: int = 12,
    include_geometry: bool = False,
) -> list[dict[str, Any]]:
    """Chương 5: Trích xuất đường bao (Contour), bao lồi (cv2.convexHull) kèm Diện tích & Chu vi."""
    h, w = mask.shape[:2]
    img_area = float(max(h * w, 1))
    min_area = max(64.0, img_area * min_area_ratio)
    items: list[dict[str, Any]] = []

    if HAS_CV2:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = float(cv2.contourArea(contour))
            if area < min_area:
                continue
            x, y, bw, bh = cv2.boundingRect(contour)
            if bw * bh > 0.96 * img_area:
                continue

            hull = cv2.convexHull(contour)
            hull_area = float(cv2.contourArea(hull))
            perimeter = float(cv2.arcLength(contour, True))
            hull_perimeter = float(cv2.arcLength(hull, True))
            solidity = area / max(hull_area, 1.0)

            entry: dict[str, Any] = {
                "bbox": [int(x), int(y), int(x + bw), int(y + bh)],
                "area_px": round(area, 2),
                "area_ratio": round(area / img_area, 4),
                "perimeter_px": round(perimeter, 2),
                "hull_area_px": round(hull_area, 2),
                "hull_perimeter_px": round(hull_perimeter, 2),
                "solidity": round(min(max(solidity, 0.0), 1.0), 4),
                "contour_vertices": int(len(contour)),
                "hull_vertices": int(len(hull)),
            }
            if include_geometry:
                entry["contour"] = contour
                entry["hull"] = hull
            items.append(entry)
    else:
        from scipy.ndimage import label

        labeled, num_features = label(mask > 0)
        for idx in range(1, num_features + 1):
            ys, xs = np.where(labeled == idx)
            area = float(ys.size)
            if area < min_area:
                continue
            x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)
            if (x2 - x1) * (y2 - y1) > 0.96 * img_area:
                continue
            bw, bh = max(1, x2 - x1), max(1, y2 - y1)
            box_area = float(bw * bh)
            perim = 2.0 * (bw + bh)
            rect_pts = np.array([[[x1, y1]], [[x2, y1]], [[x2, y2]], [[x1, y2]]], dtype=np.int32)
            entry = {
                "bbox": [x1, y1, x2, y2],
                "area_px": round(area, 2),
                "area_ratio": round(area / img_area, 4),
                "perimeter_px": round(perim, 2),
                "hull_area_px": round(box_area, 2),
                "hull_perimeter_px": round(perim, 2),
                "solidity": round(min(max(area / max(box_area, 1.0), 0.0), 1.0), 4),
                "contour_vertices": 4,
                "hull_vertices": 4,
            }
            if include_geometry:
                entry["contour"] = rect_pts
                entry["hull"] = rect_pts
            items.append(entry)

    items.sort(key=lambda d: d["area_px"], reverse=True)
    selected = items[:max_rois]
    for idx, item in enumerate(selected, start=1):
        item["index"] = idx
    return selected


def extract_roi_contours(
    mask: np.ndarray,
    min_area_ratio: float = 0.015,
    max_rois: int = 12,
) -> list[list[int]]:
    """Trích xuất danh sách bounding box ứng viên [x1, y1, x2, y2] từ mặt nạ phân đoạn."""
    h, w = mask.shape[:2]
    min_area = max(64.0, h * w * min_area_ratio)
    boxes: list[tuple[float, list[int]]] = []

    if HAS_CV2:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < min_area:
                continue
            x, y, bw, bh = cv2.boundingRect(contour)
            if bw * bh > 0.96 * h * w:
                continue
            boxes.append((area, [int(x), int(y), int(x + bw), int(y + bh)]))
    else:
        from scipy.ndimage import label

        labeled, num_features = label(mask > 0)
        for idx in range(1, num_features + 1):
            ys, xs = np.where(labeled == idx)
            area = float(ys.size)
            if area < min_area:
                continue
            x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)
            if (x2 - x1) * (y2 - y1) > 0.96 * h * w:
                continue
            boxes.append((area, [x1, y1, x2, y2]))

    boxes.sort(key=lambda item: item[0], reverse=True)
    return [box for _, box in boxes[:max_rois]]


def crop_roi_regions(
    image_rgb: np.ndarray,
    roi_boxes: list[list[int]],
    pad_ratio: float = 0.15,
    max_crops: int = 4,
    max_fullframe_ratio: float = 0.72,
) -> list[tuple[np.ndarray, tuple[int, int]]]:
    """Cắt các vùng ROI có kích thước vừa/nhỏ (có đệm lề) để phóng to nhận diện chi tiết nhỏ."""
    h, w = image_rgb.shape[:2]
    img_area = max(1, h * w)
    crops: list[tuple[np.ndarray, tuple[int, int]]] = []

    for box in roi_boxes:
        if len(box) != 4:
            continue
        x1, y1, x2, y2 = box
        bw, bh = max(1, x2 - x1), max(1, y2 - y1)
        area_ratio = (bw * bh) / img_area
        # Bỏ qua ROI đã phủ gần hết khung hình vì pass toàn ảnh đã xử lý tốt
        if area_ratio >= max_fullframe_ratio or bw < 28 or bh < 28:
            continue

        pad_x = int(round(bw * pad_ratio))
        pad_y = int(round(bh * pad_ratio))
        cx1 = max(0, x1 - pad_x)
        cy1 = max(0, y1 - pad_y)
        cx2 = min(w, x2 + pad_x)
        cy2 = min(h, y2 + pad_y)
        crop = image_rgb[cy1:cy2, cx1:cx2]
        if crop.size == 0:
            continue
        crops.append((crop.copy(), (cx1, cy1)))
        if len(crops) >= max_crops:
            break

    return crops


def compute_hsv_profile(image_rgb: np.ndarray, bbox: list[int] | None = None) -> dict[str, Any]:
    """Tính thống kê màu sắc HSV và mô tả tông màu chủ đạo trong vùng bbox."""
    h_img, w_img = image_rgb.shape[:2]
    if bbox and len(bbox) == 4:
        x1 = max(0, min(w_img - 1, int(bbox[0])))
        y1 = max(0, min(h_img - 1, int(bbox[1])))
        x2 = max(x1 + 1, min(w_img, int(bbox[2])))
        y2 = max(y1 + 1, min(h_img, int(bbox[3])))
        crop = image_rgb[y1:y2, x1:x2]
    else:
        crop = image_rgb

    hsv = _rgb_to_hsv_numpy(crop)
    sat_ch = hsv[:, :, 1]
    val_ch = hsv[:, :, 2]
    sat_mean = float(sat_ch.mean())
    val_mean = float(val_ch.mean())

    # Tính trung bình góc vòng (circular mean) trên kênh Hue để tránh lỗi nhảy 0 <-> 179 của màu đỏ
    # và bỏ qua vùng nền trắng/xám ít bão hòa ở các góc của bounding box.
    fg_mask = sat_ch > 35
    hue_vals = hsv[:, :, 0][fg_mask] if np.any(fg_mask) else hsv[:, :, 0].ravel()
    angles = hue_vals.astype(np.float32) * (2.0 * np.pi / 180.0)
    mean_angle = float(np.arctan2(np.sin(angles).mean(), np.cos(angles).mean()))
    if mean_angle < 0.0:
        mean_angle += 2.0 * np.pi
    hue_mean = (mean_angle * 180.0 / (2.0 * np.pi)) % 180.0

    if sat_mean < 45:
        color_tag = "Trắng / Kem" if val_mean >= 150 else "Xám / Tối"
    elif hue_mean <= 10 or hue_mean >= 165:
        color_tag = "Đỏ"
    elif hue_mean <= 22:
        color_tag = "Cam / Nâu"
    elif hue_mean <= 34:
        color_tag = "Vàng"
    elif hue_mean <= 85:
        color_tag = "Xanh lá"
    elif hue_mean <= 130:
        color_tag = "Xanh dương / Bạc"
    else:
        color_tag = "Tím"

    return {
        "hue_mean": round(hue_mean, 2),
        "saturation_mean": round(sat_mean, 2),
        "value_mean": round(val_mean, 2),
        "dominant_color_vi": color_tag,
    }


def run_preprocessing_pipeline(
    image_path: str | Path,
    config: PreprocessConfig | None = None,
    collect_steps: bool = True,
) -> PreprocessResult:
    """Chạy toàn bộ chuỗi tiền xử lý ảnh thích nghi cho ảnh nguyên liệu đầu vào."""
    cfg = config or PreprocessConfig()
    start_t = time.perf_counter()

    original_rgb = load_image_rgb(image_path)
    quality = assess_image_quality(original_rgb)
    working = original_rgb.copy()
    applied_steps: list[str] = ["exif_orient_rgb"]
    steps: dict[str, np.ndarray] = {}

    if collect_steps:
        steps["01_original"] = original_rgb.copy()

    gamma_used = 1.0
    if cfg.enable_adaptive_gamma:
        working, gamma_used = adaptive_gamma_correction(working, quality["brightness_mean"])
        if gamma_used != 1.0:
            applied_steps.append(f"adaptive_gamma_{gamma_used}")

    if cfg.enable_white_balance:
        working = gray_world_white_balance(working)
        applied_steps.append("gray_world_white_balance")
        if collect_steps:
            steps["02_white_balance"] = working.copy()

    if cfg.enable_clahe:
        clip_limit = cfg.clahe_clip_limit + (0.6 if quality["contrast_std"] < 38.0 else 0.0)
        working = apply_clahe_lab(
            working,
            clip_limit=clip_limit,
            tile_grid_size=cfg.clahe_tile_grid,
        )
        applied_steps.append("clahe_lab")
        if collect_steps:
            steps["03_clahe_lab"] = working.copy()

    if cfg.denoise_method and cfg.denoise_method.lower() != "none":
        working = denoise_image(working, method=cfg.denoise_method)
        applied_steps.append(f"denoise_{cfg.denoise_method.lower()}")
        if collect_steps:
            steps["04_denoised"] = working.copy()

    sharpen_applied = False
    if cfg.enable_adaptive_sharpen and quality["sharpness_laplacian"] < cfg.sharpen_laplacian_threshold:
        working = unsharp_mask_sharpen(working, amount=cfg.sharpen_amount)
        sharpen_applied = True
        applied_steps.append("unsharp_mask_sharpen")

    edges = detect_edges_canny(working, cfg.canny_low, cfg.canny_high)
    hsv_mask = segment_foreground_hsv(working)
    contour_hull_items = analyze_contours_and_convex_hull(
        hsv_mask,
        min_area_ratio=cfg.min_roi_area_ratio,
        include_geometry=collect_steps,
    )
    roi_boxes = [item["bbox"] for item in contour_hull_items]
    applied_steps.extend(
        [
            "histogram_cdf_analysis",
            "edge_operators_otsu_comparison",
            "canny_edges",
            "hsv_morphology_segmentation",
            "contour_convex_hull_roi",
        ]
    )

    hist_before = compute_histogram_cdf(original_rgb)
    hist_after = compute_histogram_cdf(working)
    edge_maps: dict[str, np.ndarray] = {}
    edge_metrics: dict[str, Any] = {}
    if collect_steps:
        edge_maps, edge_metrics = compare_edge_and_threshold_operators(
            working,
            canny_low=cfg.canny_low,
            canny_high=cfg.canny_high,
        )
        steps["05_canny_edges"] = np.stack([edges, edges, edges], axis=-1)
        steps["06_hsv_mask"] = np.stack([hsv_mask, hsv_mask, hsv_mask], axis=-1)

        roi_overlay = working.copy()
        for item in contour_hull_items:
            x1, y1, x2, y2 = item["bbox"]
            idx = item["index"]
            if HAS_CV2:
                cv2.rectangle(roi_overlay, (x1, y1), (x2, y2), (0, 210, 255), 2)
                cv2.putText(
                    roi_overlay,
                    f"ROI#{idx}",
                    (x1 + 4, max(18, y1 + 18)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 210, 255),
                    2,
                )
        steps["07_roi_contours"] = roi_overlay

        # Xuất thêm 3 ảnh minh họa đúng slide môn học (Chương 3, Chương 4, Chương 5)
        from image_processing.visualizer import (
            draw_contours_and_convex_hull,
            render_edge_comparison_grid,
            render_histogram_cdf_comparison,
        )

        steps["09_ch3_histogram_cdf"] = render_histogram_cdf_comparison(
            original_rgb, working, hist_before, hist_after
        )
        steps["10_ch4_edges_otsu"] = render_edge_comparison_grid(edge_maps, edge_metrics)
        steps["11_ch5_contour_convex_hull"] = draw_contours_and_convex_hull(
            working, contour_hull_items
        )

    contour_hull_summary = [
        {k: v for k, v in item.items() if k not in {"contour", "hull"}}
        for item in contour_hull_items
    ]

    elapsed_ms = round((time.perf_counter() - start_t) * 1000.0, 2)
    h, w = original_rgb.shape[:2]

    return PreprocessResult(
        original_rgb=original_rgb,
        enhanced_rgb=working,
        steps=steps,
        roi_boxes=roi_boxes,
        applied_steps=applied_steps,
        metrics={
            "width": int(w),
            "height": int(h),
            "processing_time_ms": elapsed_ms,
            "candidate_roi_count": len(roi_boxes),
            "opencv_backend": HAS_CV2,
            "quality_assessment": quality,
            "gamma_applied": gamma_used,
            "sharpen_applied": sharpen_applied,
            "hsv_global": compute_hsv_profile(working),
            "histogram_cdf": {
                "before": {k: v for k, v in hist_before.items() if k not in {"histogram", "cdf_normalized"}},
                "after": {k: v for k, v in hist_after.items() if k not in {"histogram", "cdf_normalized"}},
            },
            "edge_comparison": edge_metrics,
            "contour_convex_hull": contour_hull_summary,
        },
    )
