"""Tiện ích dùng chung cho tải, xác thực, khử trùng lặp và chuẩn hóa nhãn dataset."""

from __future__ import annotations

import hashlib
import io
import json
import unicodedata
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEFAULT_USER_AGENT = (
    "NutriChefIngredientDatasetBuilder/1.0 "
    "(Educational Image Processing Project; Python urllib)"
)


def load_dataset_sources(path: Path | None = None) -> dict[str, Any]:
    """Đọc cấu hình nguồn dữ liệu cho 39 lớp nguyên liệu tiếng Việt."""
    cfg_path = path or (PROJECT_ROOT / "config" / "dataset_sources.json")
    with open(cfg_path, "r", encoding="utf-8") as f:
        return json.load(f)


def normalize_alias_key(text: str) -> str:
    """Chuẩn hóa nhãn tiếng Anh hoặc tiếng Việt để tra cứu đồng nghĩa."""
    nfc = unicodedata.normalize("NFC", str(text or "")).strip().lower()
    nfd = unicodedata.normalize("NFD", nfc)
    no_accent = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
    no_accent = no_accent.replace("đ", "d")
    cleaned = "".join(ch if ch.isalnum() else " " for ch in no_accent)
    return " ".join(cleaned.split())


def build_external_alias_map(sources_cfg: dict[str, Any] | None = None) -> dict[str, dict[str, Any]]:
    """Ánh xạ từ mọi alias tiếng Anh/Việt sang thông tin lớp chuẩn (id, slug, name_vi)."""
    cfg = sources_cfg or load_dataset_sources()
    alias_map: dict[str, dict[str, Any]] = {}
    for cls in cfg.get("sources", []):
        candidates = [
            cls.get("name_vi", ""),
            cls.get("slug", ""),
            *cls.get("openimages_classes", []),
            *cls.get("external_aliases", []),
        ]
        for cand in candidates:
            key = normalize_alias_key(cand)
            if key and key not in alias_map:
                alias_map[key] = cls
    return alias_map


def count_class_images(raw_dir: Path, slug: str) -> int:
    """Đếm số ảnh hợp lệ hiện có của một lớp trong thư mục raw_dir."""
    cls_dir = raw_dir / slug
    if not cls_dir.exists():
        return 0
    return sum(1 for p in cls_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def compute_dhash(image: Image.Image, hash_size: int = 8) -> str:
    """Tính perceptual difference hash (dHash) 64-bit để phát hiện ảnh gần giống nhau."""
    gray = image.convert("L").resize((hash_size + 1, hash_size))
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = "".join("1" if val else "0" for val in diff.flatten())
    return f"{int(bits, 2):016x}"


def validate_and_save_image_bytes(
    raw_bytes: bytes,
    dest_path: Path,
    min_size: int = 200,
) -> tuple[bool, str, str]:
    """Kiểm tra bytes có phải ảnh hợp lệ >= min_size và lưu về dạng JPEG RGB.

    Trả về (ok, md5_or_reason, dhash).
    """
    if not raw_bytes or len(raw_bytes) < 2048:
        return False, "too_small_bytes", ""

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.load()
            w, h = img.size
            if w < min_size or h < min_size:
                return False, f"resolution_too_low_{w}x{h}", ""
            aspect = max(w, h) / max(1, min(w, h))
            if aspect > 4.5:
                return False, "extreme_aspect_ratio", ""

            rgb = img.convert("RGB")
            dhash = compute_dhash(rgb)
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            out_buf = io.BytesIO()
            rgb.save(out_buf, format="JPEG", quality=92)
            jpeg_bytes = out_buf.getvalue()
            md5 = hashlib.md5(jpeg_bytes).hexdigest()
            dest_path.write_bytes(jpeg_bytes)
            return True, md5, dhash
    except Exception as exc:
        return False, f"invalid_image:{exc}", ""


def http_get_bytes(url: str, timeout: int = 20, headers: dict[str, str] | None = None) -> bytes:
    """Tải nội dung URL qua urllib (không phụ thuộc thư viện ngoài)."""
    req_headers = {"User-Agent": DEFAULT_USER_AGENT}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, headers=req_headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def http_get_json(url: str, timeout: int = 20, headers: dict[str, str] | None = None) -> Any:
    """Gọi API HTTP GET trả về JSON."""
    raw = http_get_bytes(url, timeout=timeout, headers=headers)
    return json.loads(raw.decode("utf-8"))


def collect_existing_hashes(folder: Path) -> tuple[set[str], set[str]]:
    """Thu thập MD5 và dHash của các ảnh đã có trong thư mục để tránh tải trùng."""
    md5_set: set[str] = set()
    dhash_set: set[str] = set()
    if not folder.exists():
        return md5_set, dhash_set

    for p in folder.iterdir():
        if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
            continue
        try:
            data = p.read_bytes()
            md5_set.add(hashlib.md5(data).hexdigest())
            with Image.open(io.BytesIO(data)) as img:
                dhash_set.add(compute_dhash(img))
        except Exception:
            continue
    return md5_set, dhash_set
