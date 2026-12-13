"""Tạo cấu hình 81 món ăn tiếng Việt (`config/dishes_vi.json` và `config/dish_sources.json`)
từ `Data.sql` (#1-#51) và `video_links.txt` (#52-#81) để thu thập ảnh & train YOLO-cls.
"""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Any

NHAP_MON_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = NHAP_MON_ROOT.parent


def slugify_vi(text: str) -> str:
    nfc = unicodedata.normalize("NFC", text).strip().lower()
    nfd = unicodedata.normalize("NFD", nfc)
    no_accent = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
    no_accent = no_accent.replace("đ", "d")
    cleaned = re.sub(r"[^a-z0-9]+", "_", no_accent).strip("_")
    return cleaned


DISH_TYPE_EN = {
    "MAIN_DISH": "Vietnamese main course dish",
    "SIDE_DISH": "Vietnamese side dish",
    "SOUP": "Vietnamese soup bowl",
    "APPETIZER": "Vietnamese salad appetizer",
    "DRINK": "Vietnamese beverage drink glass",
    "DESSERT": "Vietnamese sweet dessert",
}

TERM_TRANSLATIONS: list[tuple[str, str]] = [
    ("bún đậu mắm tôm", "bun dau mam tom Vietnamese fried tofu vermicelli shrimp paste"),
    ("thịt kho tàu trứng cút", "thit kho tau Vietnamese braised pork belly with quail eggs"),
    ("phở bò", "Vietnamese beef pho noodle soup"),
    ("sườn non ram mặn ngọt", "Vietnamese caramelized glazed pork ribs"),
    ("cá lóc kho tiêu", "Vietnamese braised snakehead fish in claypot"),
    ("tôm sú rim mặn ngọt", "Vietnamese caramelized glazed shrimp"),
    ("gà xào nấm hương", "stir-fried chicken with shiitake mushrooms"),
    ("mực xào cần tây", "stir-fried squid with celery and carrots"),
    ("miến xào", "Vietnamese stir-fried glass noodles seafood"),
    ("cơm chiên", "Vietnamese fried rice with egg"),
    ("thịt viên sốt cà chua", "Vietnamese meatballs in tomato sauce"),
    ("ức gà nướng mật ong", "honey lemon lemongrass grilled chicken breast"),
    ("cá basa áp chảo", "pan-seared basa fish fillet turmeric dill"),
    ("canh chua nghêu", "Vietnamese sour clam tomato pineapple soup"),
    ("canh rau ngót", "Vietnamese star gooseberry soup with minced pork"),
    ("canh bầu nấu tôm", "Vietnamese bottle gourd soup with shrimp"),
    ("canh bí đỏ", "Vietnamese pumpkin peanut pork soup"),
    ("rau muống xào tỏi", "Vietnamese stir-fried morning glory with garlic"),
    ("cải thìa xào nấm", "bok choy stir-fried with shiitake mushrooms oyster sauce"),
    ("đậu hũ non hấp trứng", "steamed silken tofu with egg and minced pork"),
    ("gỏi xoài xanh", "Vietnamese green mango salad with dried shrimp"),
    ("salad ức gà bơ", "chicken breast avocado salad"),
    ("trà chanh sả", "iced lemongrass lime honey tea"),
    ("sữa chua trái cây", "fruit yogurt bowl with chia seeds"),
    ("bánh chuối yến mạch", "oatmeal banana pancake"),
    ("chè đậu xanh hạt sen", "Vietnamese mung bean lotus seed sweet soup"),
    ("chè ngô", "Vietnamese sweet corn coconut pudding"),
    ("sinh tố bơ xoài", "avocado mango yogurt smoothie"),
    ("táo áp chảo", "pan-seared cinnamon honey apples"),
    ("thanh long sữa chua", "dragon fruit yogurt bowl with cashews"),
    ("chè đậu đỏ", "Vietnamese red bean sweet soup with coconut milk"),
    ("cá hồi áp chảo", "pan-seared salmon fillet"),
    ("cá hồi kho tộ", "Vietnamese braised salmon in claypot"),
    ("canh chua cá hồi", "Vietnamese sour salmon soup"),
    ("canh cá hồi", "Vietnamese salmon ginger soup"),
    ("trứng chiên", "Vietnamese omelette fried eggs"),
    ("trứng cuộn", "rolled egg omelette with scallions"),
    ("trứng đúc đậu phụ", "fried egg tofu patty"),
    ("trứng hấp đậu phụ", "steamed egg with tofu and tomato"),
    ("đậu phụ sốt cà chua", "tofu in tomato sauce Vietnamese dish"),
    ("đậu phụ tẩm hành", "Vietnamese fried tofu with scallion oil"),
    ("đậu rán", "Vietnamese crispy fried tofu"),
    ("canh trứng cà chua", "Vietnamese egg drop tomato soup"),
    ("gà rang gừng", "Vietnamese ginger braised chicken"),
    ("ức gà", "boiled or cooked chicken breast dish"),
    ("thịt bò xào", "Vietnamese stir-fried beef"),
    ("bò hầm cà rốt", "Vietnamese beef stew with carrots"),
    ("bò kho", "Vietnamese braised beef"),
    ("bún bò xào", "Vietnamese beef vermicelli noodle bowl"),
    ("bún xào", "Vietnamese stir-fried rice vermicelli"),
    ("bún trộn", "Vietnamese mixed rice vermicelli bowl"),
    ("salad", "fresh vegetable salad"),
    ("nộm", "Vietnamese shredded salad"),
    ("nước chanh gừng", "ginger lemon drink"),
    ("nước thanh lọc", "lemon lemongrass ginger detox drink"),
    ("cá kho gừng", "Vietnamese braised fish with ginger"),
]


def translate_dish_hint(name_vi: str, dish_type: str) -> str:
    low = name_vi.lower()
    for key, en in TERM_TRANSLATIONS:
        if key in low:
            return en
    return DISH_TYPE_EN.get(dish_type, "Vietnamese cooked dish")


def extract_81_dishes() -> list[dict[str, Any]]:
    sql_text = (REPO_ROOT / "Data.sql").read_text(encoding="utf-8")
    if "-- Món 1:" not in sql_text:
        raise RuntimeError("Không tìm thấy -- Món 1: trong Data.sql")
    recipe_section = sql_text.split("-- Món 1:", 1)[1].split(
        "INSERT INTO recipe_ingredient_map", 1
    )[0]

    sql_rows: list[tuple[str, str]] = []
    for m in re.finditer(r"(?:^|\n)\s*\(\s*\d+\s*,\s*'([^']+)'", recipe_section):
        title = m.group(1)
        tail = recipe_section[m.end() : m.end() + 1500]
        dt = re.search(r"'(MAIN_DISH|SIDE_DISH|SOUP|APPETIZER|DRINK|DESSERT)'", tail)
        sql_rows.append((title, dt.group(1) if dt else "MAIN_DISH"))
    dishes_by_id: dict[int, tuple[str, str]] = {}
    for idx, (title, dtype) in enumerate(sql_rows, 1):
        dishes_by_id[idx] = (title.strip(), dtype.strip())

    vl_text = (REPO_ROOT / "video_links.txt").read_text(encoding="utf-8")
    for num_str, title, dtype in re.findall(r"^## #(\d+) - (.+?) \(([^)]+)\)$", vl_text, re.M):
        num = int(num_str)
        if num not in dishes_by_id:
            dishes_by_id[num] = (title.strip(), dtype.strip())

    result: list[dict[str, Any]] = []
    for class_id, recipe_id in enumerate(sorted(dishes_by_id)):
        name_vi, dish_type = dishes_by_id[recipe_id]
        slug = slugify_vi(name_vi)
        result.append(
            {
                "id": class_id,
                "recipe_id": recipe_id,
                "slug": slug,
                "name_vi": name_vi,
                "dish_type": dish_type,
            }
        )
    return result


def build_configs() -> tuple[dict[str, Any], dict[str, Any]]:
    dishes = extract_81_dishes()

    dishes_vi = {
        "version": "1.0.0",
        "description": f"Danh mục {len(dishes)} món ăn tiếng Việt tổng hợp từ Data.sql và video_links.txt",
        "num_classes": len(dishes),
        "classes": dishes,
    }

    sources: list[dict[str, Any]] = []
    for d in dishes:
        name_vi = d["name_vi"]
        dish_type = d["dish_type"]
        en_hint = translate_dish_hint(name_vi, dish_type)
        type_en = DISH_TYPE_EN.get(dish_type, "Vietnamese cooked dish")

        sources.append(
            {
                "id": d["id"],
                "recipe_id": d["recipe_id"],
                "slug": d["slug"],
                "name_vi": name_vi,
                "dish_type": dish_type,
                "openimages_classes": [],
                "wikimedia_queries": [en_hint],
                "openverse_queries": [en_hint],
                "bing_queries": [
                    f"món {name_vi} cách làm",
                    f"{name_vi} ngon",
                    f"{en_hint} plated food photo",
                ],
                "clip_prompts": [
                    f"a photo of a prepared {type_en}, specifically {en_hint}",
                    f"a plated serving or bowl of {en_hint} ready to eat",
                ],
                "negative_prompts": [
                    "uncooked raw meat, raw vegetables, or raw ingredients on a cutting board before cooking",
                    "text recipe card, screenshot, diagram, or empty plate",
                ],
            }
        )

    dish_sources = {
        "version": "1.0.0",
        "description": f"Cấu hình nguồn ảnh và prompt CLIP cho {len(dishes)} món ăn tiếng Việt",
        "sources": sources,
    }
    return dishes_vi, dish_sources


SEASONING_BLACKLIST = {
    "muối",
    "đường",
    "nước mắm",
    "nước tương",
    "dầu ăn",
    "dầu hào",
    "tiêu",
    "giấm gạo",
    "bột năng",
    "bột quế",
    "mật ong",
}


def extract_dish_ingredients_map(dishes: list[dict[str, Any]]) -> dict[str, Any]:
    """Trích xuất danh sách nguyên liệu chính (đã lọc gia vị cơ bản) cho cả 81 món từ Data.sql."""
    sql_text = (REPO_ROOT / "Data.sql").read_text(encoding="utf-8")
    by_title: dict[str, list[str]] = {}

    # 1. Món #1 - #51: JSONB array trong INSERT INTO recipe
    recipe_section = sql_text.split("-- Món 1:", 1)[1].split(
        "INSERT INTO recipe_ingredient_map", 1
    )[0]
    for m in re.finditer(r"(?:^|\n)\s*\(\s*\d+\s*,\s*'([^']+)'", recipe_section):
        title = m.group(1).strip()
        tail = recipe_section[m.end() : m.end() + 1800]
        arr_m = re.search(r"'(\[\s*\{.*?\}\s*\])'::JSONB", tail, re.S)
        if arr_m:
            try:
                items = json.loads(arr_m.group(1))
                names = [
                    str(it["name"]).strip()
                    for it in items
                    if it.get("name") and str(it["name"]).strip().lower() not in SEASONING_BLACKLIST
                ]
                by_title[title.lower()] = list(dict.fromkeys(names))
            except json.JSONDecodeError:
                pass

    # 2. Món #52 - #81: khối DO $$ dùng FROM (VALUES ('Tên nguyên liệu', qty, unit), ...)
    for m in re.finditer(
        r"INSERT INTO recipe\s*\([^)]+\)\s*SELECT\s+\d+\s*,\s*'([^']+)'(.*?)RETURNING recipe_id",
        sql_text,
        re.S,
    ):
        title = m.group(1).strip()
        body = m.group(2)
        val_m = re.search(r"FROM\s*\(VALUES\s*(.*?)\)\s*AS\s*v\(", body, re.S)
        if val_m:
            names = [
                n.strip()
                for n in re.findall(r"\(\s*'([^']+)'\s*,", val_m.group(1))
                if n.strip().lower() not in SEASONING_BLACKLIST
            ]
            by_title[title.lower()] = list(dict.fromkeys(names))

    by_slug: dict[str, Any] = {}
    for d in dishes:
        ings = by_title.get(d["name_vi"].lower(), [])
        by_slug[d["slug"]] = {
            "recipe_id": d["recipe_id"],
            "name_vi": d["name_vi"],
            "dish_type": d["dish_type"],
            "ingredients": ings,
        }
    return {
        "version": "1.0.0",
        "num_dishes": len(by_slug),
        "dishes": by_slug,
    }


def main() -> None:
    dishes_vi, dish_sources = build_configs()
    dish_ing_map = extract_dish_ingredients_map(dishes_vi["classes"])
    cfg_dir = NHAP_MON_ROOT / "config"
    (cfg_dir / "dishes_vi.json").write_text(
        json.dumps(dishes_vi, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (cfg_dir / "dish_sources.json").write_text(
        json.dumps(dish_sources, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (cfg_dir / "dish_ingredients_map.json").write_text(
        json.dumps(dish_ing_map, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with_ings = sum(1 for v in dish_ing_map["dishes"].values() if v["ingredients"])
    print(
        f"Đã tạo dishes_vi.json ({dishes_vi['num_classes']} món), "
        f"dish_sources.json và dish_ingredients_map.json ({with_ings}/{len(dish_ing_map['dishes'])} món có nguyên liệu)."
    )


if __name__ == "__main__":
    main()
