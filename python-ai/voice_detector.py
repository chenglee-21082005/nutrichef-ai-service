"""Module nhận diện nguyên liệu qua giọng nói tiếng Việt (/detect/voice)."""

from __future__ import annotations

import json
import re
import shutil
import time
import unicodedata
from pathlib import Path
from typing import Any

import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]

VOICE_INGREDIENT_ALIASES: dict[str, list[str]] = {
    "Thịt gà": ["thịt gà", "ức gà", "gà", "gà ta"],
    "Thịt bò": ["thịt bò", "bò nạc", "bò", "thăn bò"],
    "Thịt lợn": ["thịt heo", "thịt lợn", "ba chỉ", "nạc vai"],
    "Súp lơ": ["súp lơ", "bông cải", "bông cải xanh", "bắp cải"],
    "Rau xanh": ["rau muống", "rau cải", "bắp cải", "xà lách", "cải kale", "cải thìa", "cần tây"],
    "Đậu phụ": ["đậu hũ", "tàu hũ"],
    "Hành lá": ["hành hoa", "hành"],
    "Bánh mì": ["bánh mỳ", "sandwich"],
    "Bánh ngọt": ["bánh kem", "bánh quy", "donut", "cake"],
    "Ớt": ["ớt tươi", "ớt đỏ", "ớt xanh"],
    "Khoai tây": ["khoai tây", "khoai tây bi"],
    "Khoai lang": ["khoai lang", "khoai lang tím"],
    "Tôm": ["tôm sú", "tôm"],
    "Cá": ["cá basa", "cá hồi", "cá trê"],
    "Cà chua": ["cà chua", "trái cà chua", "quả cà chua"],
    "Trứng": ["trứng", "quả trứng", "hột gà", "trứng gà", "trứng vịt"],
}


def normalize_voice_text(text: str) -> str:
    if not text:
        return ""
    text = unicodedata.normalize("NFC", str(text))
    lowered = text.strip().lower()
    only_text = re.sub(r"[^\w\s]", " ", lowered)
    return re.sub(r"\s+", " ", only_text).strip()


class VoiceIngredientDetector:
    """Nhận diện nguyên liệu từ file âm thanh bằng Google Speech Recognition (vi-VN)."""

    def __init__(
        self,
        catalog_path: Path | None = None,
        backend_ingredients_url: str = "http://localhost:3000/api/internal/all-ingredients",
    ) -> None:
        self.catalog_path = catalog_path or (PROJECT_ROOT / "config" / "ingredients_vi.json")
        self.backend_ingredients_url = backend_ingredients_url
        self.whitelist: set[str] = set()
        self.matchers: list[tuple[re.Pattern[str], str]] = []
        self.reload_matchers()

    def reload_matchers(self) -> None:
        alias_map: dict[str, str] = {}
        whitelist: set[str] = set(VOICE_INGREDIENT_ALIASES.keys())

        if self.catalog_path.exists():
            catalog = json.loads(self.catalog_path.read_text(encoding="utf-8"))
            for item in catalog.get("classes", []):
                canonical = str(item.get("name_vi", "")).strip()
                if not canonical:
                    continue
                whitelist.add(canonical)
                for candidate in [canonical, *item.get("db_names", []), *item.get("aliases", [])]:
                    norm = normalize_voice_text(str(candidate))
                    if norm and norm not in alias_map:
                        alias_map[norm] = canonical

        try:
            resp = requests.get(self.backend_ingredients_url, timeout=3)
            if resp.status_code == 200:
                db_items = resp.json()
                for item in db_items:
                    name = str(item.get("name") if isinstance(item, dict) else item).strip()
                    if name:
                        whitelist.add(name)
        except Exception:
            pass

        for canonical in whitelist:
            norm = normalize_voice_text(canonical)
            if norm and norm not in alias_map:
                alias_map[norm] = canonical

        for canonical, aliases in VOICE_INGREDIENT_ALIASES.items():
            for alias in aliases:
                norm = normalize_voice_text(alias)
                if norm:
                    alias_map[norm] = canonical

        self.whitelist = whitelist
        sorted_aliases = sorted(alias_map.items(), key=lambda kv: len(kv[0]), reverse=True)
        self.matchers = [
            (re.compile(rf"(?:^|\s){re.escape(alias)}(?:\s|$)", re.IGNORECASE), canonical)
            for alias, canonical in sorted_aliases
        ]

    @staticmethod
    def convert_to_wav(input_path: Path, output_path: Path) -> tuple[bool, str]:
        try:
            with open(input_path, "rb") as f:
                if f.read(4) == b"RIFF":
                    shutil.copyfile(input_path, output_path)
                    return True, "Already WAV"

            from pydub import AudioSegment  # type: ignore

            sound = AudioSegment.from_file(str(input_path))
            sound.set_channels(1).export(str(output_path), format="wav")
            return True, "Success"
        except ImportError as exc:
            return False, f"Thiếu thư viện pydub/ffmpeg: {exc}"
        except Exception as exc:
            err_str = str(exc)
            if "ffprobe" in err_str or "ffmpeg" in err_str:
                return False, "SERVER_MISSING_FFMPEG"
            return False, err_str

    def predict(self, audio_path: Path, temp_dir: Path) -> tuple[dict[str, Any], int]:
        try:
            import speech_recognition as sr  # type: ignore
        except ImportError:
            return {
                "status": "error",
                "error": "Chưa cài SpeechRecognition. Hãy chạy `pip install SpeechRecognition`.",
            }, 503

        wav_path = temp_dir / f"voice_{int(time.time() * 1000)}.wav"
        recognizer = sr.Recognizer()
        try:
            ok, err_code = self.convert_to_wav(audio_path, wav_path)
            if not ok:
                if err_code == "SERVER_MISSING_FFMPEG":
                    return {
                        "status": "error",
                        "error": "Lỗi Server: Thiếu FFmpeg để đọc âm thanh.",
                        "solution": "Cài FFmpeg trên server hoặc Dockerfile (`apt-get install ffmpeg`).",
                    }, 500
                return {"status": "error", "error": f"Lỗi chuyển đổi âm thanh: {err_code}"}, 400

            with sr.AudioFile(str(wav_path)) as source:
                recognizer.adjust_for_ambient_noise(source, duration=0.5)
                audio = recognizer.record(source)
                text = recognizer.recognize_google(audio, language="vi-VN")

            found: set[str] = set()
            padded = f" {normalize_voice_text(text)} "
            for pattern, canonical in self.matchers:
                if pattern.search(padded):
                    found.add(canonical)

            detected = sorted(found)
            return {
                "status": "success",
                "raw_text": text,
                "detected_ingredients": detected,
            }, 200
        except sr.UnknownValueError:
            return {"status": "fail", "error": "AI không nghe rõ bạn nói gì"}, 422
        finally:
            if wav_path.exists():
                try:
                    wav_path.unlink()
                except OSError:
                    pass
