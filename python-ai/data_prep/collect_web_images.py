"""Thu thập ảnh nguyên liệu chất lượng cao (Bing via icrawler + Wikimedia Commons + Openverse)
và kiểm chứng chéo bằng bộ lọc sắc nét (Laplacian) + bộ lọc ngữ nghĩa CLIP để tránh ảnh sai lớp.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import logging
import re
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

PYTHON_AI_ROOT = Path(__file__).resolve().parents[1]
if str(PYTHON_AI_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_AI_ROOT))

from data_prep.dataset_common import (  # noqa: E402
    IMAGE_EXTS,
    PROJECT_ROOT,
    collect_existing_hashes,
    count_class_images,
    http_get_bytes,
    http_get_json,
    load_dataset_sources,
    validate_and_save_image_bytes,
)
from data_prep.dataset_quality import evaluate_image_purity, is_clean_title_or_url  # noqa: E402
from image_processing.pipeline import load_image_rgb  # noqa: E402

ALLOWED_MIMES = {"image/jpeg", "image/png", "image/webp"}

WATERMARK_DOMAINS = (
    "alamy.com",
    "dreamstime.com",
    "shutterstock.com",
    "istockphoto.com",
    "gettyimages.com",
    "123rf.com",
    "depositphotos.com",
    "vecteezy.com",
    "bigstockphoto.com",
    "canstockphoto.com",
    "colourbox.com",
)

BING_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}


def _is_non_watermarked_url(url: str) -> bool:
    low = str(url or "").lower()
    return not any(dom in low for dom in WATERMARK_DOMAINS)


def search_bing_urls(query: str, limit: int = 45) -> list[str]:
    """Tìm URL ảnh trực tiếp từ Bing Images async endpoint (lọc bỏ stock watermark & từ khóa bẩn)."""
    urls: list[str] = []
    seen: set[str] = set()
    q_enc = urllib.parse.quote(query)

    for offset in (0, 35, 70):
        if len(urls) >= limit:
            break
        api_url = (
            f"https://www.bing.com/images/async?q={q_enc}"
            f"&first={offset}&count=35&adlt=moderate&qft=+filterui:photo-photo"
        )
        try:
            req = urllib.request.Request(api_url, headers=BING_HEADERS)
            with urllib.request.urlopen(req, timeout=15) as resp:
                body = resp.read().decode("utf-8", errors="ignore")
        except Exception:
            continue

        for raw_match in re.findall(r'murl&quot;:&quot;(https?://[^&]+?)&quot;', body):
            clean_url = html.unescape(raw_match).strip()
            if not clean_url or clean_url in seen:
                continue
            if not _is_non_watermarked_url(clean_url):
                continue
            if not is_clean_title_or_url(clean_url):
                continue
            seen.add(clean_url)
            urls.append(clean_url)
            if len(urls) >= limit:
                break

    return urls


def search_wikimedia_urls(query: str, limit: int = 40) -> list[str]:
    """Tìm URL ảnh JPEG/PNG (bản 640px) từ Wikimedia Commons MediaWiki API."""
    params = urllib.parse.urlencode(
        {
            "action": "query",
            "format": "json",
            "generator": "search",
            "gsrsearch": query,
            "gsrnamespace": "6",
            "gsrlimit": str(min(limit, 50)),
            "prop": "imageinfo",
            "iiprop": "url|size|mime",
            "iiurlwidth": "640",
        }
    )
    api_url = f"https://commons.wikimedia.org/w/api.php?{params}"
    try:
        data = http_get_json(api_url, timeout=20)
    except Exception:
        return []

    pages = data.get("query", {}).get("pages", {})
    urls: list[str] = []
    for page in pages.values():
        infos = page.get("imageinfo") or []
        if not infos:
            continue
        info = infos[0]
        title = str(page.get("title") or "")
        mime = str(info.get("mime") or "").lower()
        width = int(info.get("width") or 0)
        height = int(info.get("height") or 0)
        img_url = info.get("thumburl") or info.get("url")
        if not img_url or mime not in ALLOWED_MIMES:
            continue
        if width < 280 or height < 280:
            continue
        if not is_clean_title_or_url(title) or not is_clean_title_or_url(str(img_url)):
            continue
        urls.append(str(img_url))
    return urls


def search_openverse_urls(query: str, limit: int = 30) -> list[str]:
    """Tìm URL ảnh miễn phí từ Openverse API."""
    params = urllib.parse.urlencode(
        {
            "q": query,
            "page_size": str(min(limit, 20)),
            "format": "json",
        }
    )
    api_url = f"https://api.openverse.org/v1/images/?{params}"
    try:
        data = http_get_json(api_url, timeout=20)
    except Exception:
        return []

    urls: list[str] = []
    for item in data.get("results", []):
        img_url = item.get("url")
        title = str(item.get("title") or "")
        if img_url and str(img_url).startswith("http"):
            if is_clean_title_or_url(title) and is_clean_title_or_url(str(img_url)):
                urls.append(str(img_url))
    return urls


def _crawl_bing_to_dir(
    queries: list[str],
    temp_dir: Path,
    max_per_query: int = 35,
    max_total_urls: int = 90,
    workers: int = 12,
) -> list[Path]:
    """Tìm URL ảnh từ Bing Images và tải song song vào thư mục tạm."""
    temp_dir.mkdir(parents=True, exist_ok=True)
    urls: list[str] = []
    seen: set[str] = set()
    for q in queries:
        if len(urls) >= max_total_urls:
            break
        for u in search_bing_urls(q, limit=max_per_query):
            if u not in seen:
                seen.add(u)
                urls.append(u)
                if len(urls) >= max_total_urls:
                    break

    if not urls:
        return []

    downloaded: list[Path] = []
    with ThreadPoolExecutor(max_workers=max(8, workers)) as pool:
        futs = {
            pool.submit(_download_url_candidate, u, temp_dir / f"b_{i:04d}.jpg"): temp_dir / f"b_{i:04d}.jpg"
            for i, u in enumerate(urls)
        }
        for fut in as_completed(futs):
            p = futs[fut]
            if fut.result() and p.exists():
                downloaded.append(p)

    return sorted(downloaded)


def _download_url_candidate(url: str, temp_dest: Path, min_size: int = 224) -> bool:
    for attempt in range(2):
        try:
            raw_bytes = http_get_bytes(url, timeout=6)
            ok, _, _ = validate_and_save_image_bytes(raw_bytes, temp_dest, min_size=min_size)
            return ok
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 503) and attempt == 0:
                time.sleep(0.5)
                continue
            return False
        except Exception:
            return False
    return False


def _filter_and_commit_candidates(
    candidate_paths: list[Path],
    cls_dir: Path,
    slug: str,
    cid: int,
    needed: int,
    md5_seen: set[str],
    dhash_seen: set[str],
    sem_filter: Any | None = None,
    min_sharpness: float = 55.0,
) -> int:
    """Chạy kiểm tra chất lượng + CLIP semantic filter rồi mới chuyển ảnh đạt vào cls_dir."""
    if not candidate_paths or needed <= 0:
        return 0

    normalized_paths: list[tuple[Path, str, str]] = []
    norm_dir = cls_dir / ".tmp_norm"
    norm_dir.mkdir(parents=True, exist_ok=True)

    try:
        for idx, cand in enumerate(candidate_paths):
            out_cand = norm_dir / f"cand_{idx:04d}.jpg"
            try:
                raw_bytes = cand.read_bytes()
            except Exception:
                continue
            ok, md5, dhash = validate_and_save_image_bytes(raw_bytes, out_cand, min_size=224)
            if not ok or md5 in md5_seen or (dhash and dhash in dhash_seen):
                out_cand.unlink(missing_ok=True)
                continue

            try:
                img_rgb = load_image_rgb(out_cand)
            except Exception:
                out_cand.unlink(missing_ok=True)
                continue

            pure_ok, _, _ = evaluate_image_purity(
                img_rgb, boxes=None, min_sharpness=min_sharpness
            )
            if not pure_ok:
                out_cand.unlink(missing_ok=True)
                continue

            normalized_paths.append((out_cand, md5, dhash))

        if not normalized_paths:
            return 0

        # Kiểm chứng ngữ nghĩa bằng CLIP nếu có
        accepted_flags = [True] * len(normalized_paths)
        if sem_filter is not None:
            scored = sem_filter.score_batch(
                [item[0] for item in normalized_paths],
                target_class_id=cid,
                min_target_sim=0.23,
                neg_margin=-0.005,
                other_margin=0.01,
            )
            accepted_flags = [ok for ok, _, _ in scored]

        added = 0
        seq = count_class_images(cls_dir.parent, slug) + 1
        for (path, md5, dhash), is_ok in zip(normalized_paths, accepted_flags):
            if not is_ok or added >= needed:
                path.unlink(missing_ok=True)
                continue
            if md5 in md5_seen or (dhash and dhash in dhash_seen):
                path.unlink(missing_ok=True)
                continue

            dest = cls_dir / f"web_{slug}_{seq:04d}.jpg"
            while dest.exists():
                seq += 1
                dest = cls_dir / f"web_{slug}_{seq:04d}.jpg"
            shutil.move(str(path), str(dest))
            md5_seen.add(md5)
            if dhash:
                dhash_seen.add(dhash)
            added += 1
            seq += 1

        return added
    finally:
        shutil.rmtree(norm_dir, ignore_errors=True)


def collect_web_images(
    raw_dir: Path,
    target_per_class: int = 70,
    only_slugs: set[str] | None = None,
    workers: int = 4,
    use_bing: bool = True,
    use_clip: bool = True,
    min_sharpness: float = 55.0,
    sources_path: Path | None = None,
    mode: str = "ingredient",
) -> dict[str, Any]:
    """Thu thập ảnh bổ sung từ Bing / Wikimedia / Openverse và lọc sạch bằng CLIP + Laplacian."""
    cfg = load_dataset_sources(sources_path)
    sem_filter = None
    if use_clip:
        try:
            from data_prep.semantic_filter_clip import SemanticIngredientFilter

            sem_filter = SemanticIngredientFilter(sources_path=sources_path, mode=mode)
            print("Đã bật bộ lọc ngữ nghĩa CLIP (ViT-B-32) khi tải ảnh.", flush=True)
        except Exception as exc:
            print(f"⚠️ Chưa bật được CLIP filter ({exc}), dùng bộ lọc hình ảnh cơ bản.", flush=True)

    report: dict[str, dict[str, int]] = {}

    total_sources = len(cfg.get("sources", []))
    for cls in cfg.get("sources", []):
        slug = cls["slug"]
        cid = int(cls["id"])
        if only_slugs and slug not in only_slugs:
            continue

        cls_dir = raw_dir / slug
        cls_dir.mkdir(parents=True, exist_ok=True)
        existing_count = count_class_images(raw_dir, slug)
        if existing_count >= target_per_class:
            report[cls["name_vi"]] = {"existing": existing_count, "added": 0, "total": existing_count}
            continue

        needed = target_per_class - existing_count
        md5_seen, dhash_seen = collect_existing_hashes(cls_dir)
        added_total = 0

        # 1. Nguồn Bing Photo Search (rất mạnh cho nguyên liệu nấu ăn cụ thể)
        if use_bing and needed > 0:
            bing_tmp = cls_dir / ".tmp_bing"
            try:
                bing_queries = cls.get("bing_queries") or cls.get("wikimedia_queries") or []
                max_urls = max(65, int(needed * 2.4))
                per_q = max(25, (max_urls // max(1, len(bing_queries))) + 5)
                cand_paths = _crawl_bing_to_dir(
                    bing_queries, bing_tmp, max_per_query=per_q, max_total_urls=max_urls, workers=12
                )
                added_bing = _filter_and_commit_candidates(
                    cand_paths,
                    cls_dir=cls_dir,
                    slug=slug,
                    cid=cid,
                    needed=needed,
                    md5_seen=md5_seen,
                    dhash_seen=dhash_seen,
                    sem_filter=sem_filter,
                    min_sharpness=min_sharpness,
                )
                added_total += added_bing
            finally:
                shutil.rmtree(bing_tmp, ignore_errors=True)

        # 2. Nguồn Wikimedia Commons + Openverse nếu vẫn còn thiếu
        remaining = target_per_class - count_class_images(raw_dir, slug)
        if remaining > 0:
            wiki_tmp = cls_dir / ".tmp_wiki"
            wiki_tmp.mkdir(parents=True, exist_ok=True)
            try:
                urls: list[str] = []
                seen_u: set[str] = set()
                for q in cls.get("wikimedia_queries", []):
                    for u in search_wikimedia_urls(q, limit=40):
                        if u not in seen_u:
                            seen_u.add(u)
                            urls.append(u)
                for q in cls.get("openverse_queries", []):
                    for u in search_openverse_urls(q, limit=20):
                        if u not in seen_u:
                            seen_u.add(u)
                            urls.append(u)

                downloaded_paths: list[Path] = []
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    futs = {
                        pool.submit(_download_url_candidate, u, wiki_tmp / f"u_{i:04d}.jpg"): wiki_tmp / f"u_{i:04d}.jpg"
                        for i, u in enumerate(urls[: remaining * 3])
                    }
                    for fut in as_completed(futs):
                        p = futs[fut]
                        if fut.result() and p.exists():
                            downloaded_paths.append(p)

                added_wiki = _filter_and_commit_candidates(
                    downloaded_paths,
                    cls_dir=cls_dir,
                    slug=slug,
                    cid=cid,
                    needed=remaining,
                    md5_seen=md5_seen,
                    dhash_seen=dhash_seen,
                    sem_filter=sem_filter,
                    min_sharpness=min_sharpness,
                )
                added_total += added_wiki
            finally:
                shutil.rmtree(wiki_tmp, ignore_errors=True)

        report[cls["name_vi"]] = {
            "existing": existing_count,
            "added": added_total,
            "total": count_class_images(raw_dir, slug),
        }
        print(
            f"  [{cid + 1:02d}/{total_sources}] {cls['name_vi']} ({slug}): "
            f"+{added_total} -> {report[cls['name_vi']]['total']} ảnh",
            flush=True,
        )

    return {"status": "success", "classes": report}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Tải ảnh nguyên liệu sạch (Bing + Wikimedia + Openverse) có lọc CLIP & độ nét"
    )
    parser.add_argument("--raw-dir", type=Path, default=PROJECT_ROOT / "dataset" / "raw")
    parser.add_argument("--sources", type=Path, default=None, help="Đường dẫn file *_sources.json")
    parser.add_argument("--mode", choices=["ingredient", "dish"], default="ingredient")
    parser.add_argument("--target-per-class", type=int, default=60)
    parser.add_argument("--classes", nargs="*", default=None, help="Danh sách slug cần tải")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--no-bing", action="store_true")
    parser.add_argument("--no-clip", action="store_true")
    parser.add_argument("--min-sharpness", type=float, default=55.0)
    args = parser.parse_args()

    only_slugs = set(args.classes) if args.classes else None
    result = collect_web_images(
        raw_dir=args.raw_dir,
        target_per_class=args.target_per_class,
        only_slugs=only_slugs,
        workers=args.workers,
        use_bing=not args.no_bing,
        use_clip=not args.no_clip,
        min_sharpness=args.min_sharpness,
        sources_path=args.sources,
        mode=args.mode,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
