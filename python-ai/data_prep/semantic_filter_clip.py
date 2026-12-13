"""Bộ lọc ngữ nghĩa ảnh-văn bản bằng CLIP (ViT-B-32) để rà soát và loại bỏ ảnh
không liên quan đến đúng lớp nguyên liệu (vd: cá cảnh dưới biển, món đã nấu chín,
bụi cỏ ngoài vườn, người, cảnh đường phố, tranh vẽ...).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

from PIL import Image

PYTHON_AI_ROOT = Path(__file__).resolve().parents[1]
if str(PYTHON_AI_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_AI_ROOT))

from data_prep.dataset_common import IMAGE_EXTS, PROJECT_ROOT, load_dataset_sources  # noqa: E402

NEGATIVE_DISTRACTORS: list[tuple[str, str]] = [
    ("aquarium_underwater", "an underwater fish, squid, or octopus swimming inside an aquarium tank or blue ocean coral reef"),
    ("cooked_dish_soup", "a cooked prepared meal, soup, stew, curry, stir-fry, braised dish, or food with sauce served in a bowl or plate"),
    ("salad_mixed_plate", "a mixed salad, pasta, pizza, hamburger, stuffed sandwich, or plated restaurant meal"),
    ("grilled_fried_food", "fried, deep-fried, breaded, grilled, roasted, or barbecued meat, tofu, or seafood with seasonings"),
    ("octopus_not_squid", "an octopus with round bulbous head and curled tentacles covered in large suction cups"),
    ("zucchini_courgette", "a green zucchini or courgette squash with thick woody stem or yellow blossom"),
    ("wild_forest_mushroom", "wild forest mushrooms, poisonous red toadstools, or inedible fungi growing on soil, moss, or tree bark"),
    ("farmland_field", "a wide outdoor agricultural farm field with dirt crop rows and sky"),
    ("wild_plant_bush", "a wild plant, tall grass bush, garden weeds, or leafy vines growing outdoors in soil"),
    ("live_animal", "a live chicken, live cow, live pig, or live farm animal standing outdoors"),
    ("halloween_card", "a carved Halloween jack-o-lantern pumpkin face or greeting card"),
    ("person_portrait", "a human person, chef, face, or portrait"),
    ("street_store_building", "a street scene, building, restaurant, market vendor stall, or grocery store"),
    ("diagram_illustration", "a black and white pencil sketch, botanical drawing, handwritten paper, text, or illustration"),
    ("pastry_dessert", "a cake, cupcake, muffin, pie, or sweet pastry dessert"),
]

DISH_NEGATIVE_DISTRACTORS: list[tuple[str, str]] = [
    ("raw_uncooked_ingredient", "uncooked raw meat, raw fish, or raw whole vegetables on a cutting board before cooking"),
    ("live_animal", "a live chicken, live cow, live pig, or live farm animal standing outdoors"),
    ("person_portrait", "a human person, chef, face, or portrait without food focus"),
    ("street_store_building", "a street scene, building, restaurant exterior, or grocery store aisle"),
    ("diagram_illustration", "a black and white pencil sketch, text recipe card, infographic, or illustration"),
]


class SemanticIngredientFilter:
    """Kiểm chứng ngữ nghĩa ảnh đầu vào khớp đúng nguyên liệu sống bằng CLIP."""

    def __init__(
        self,
        model_name: str = "ViT-B-32-quickgelu",
        pretrained: str = "openai",
        sources_path: Path | None = None,
        mode: str = "ingredient",
    ) -> None:
        try:
            import open_clip  # type: ignore
            import torch  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "Chưa cài open-clip-torch/torch trong .venv. "
                "Hãy chạy `pip install open-clip-torch`."
            ) from exc

        self._torch = torch
        self._open_clip = open_clip
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained, device=self.device
        )
        self.model.eval()
        self.tokenizer = open_clip.get_tokenizer(model_name)

        self.mode = mode
        self.neg_distractors = DISH_NEGATIVE_DISTRACTORS if mode == "dish" else NEGATIVE_DISTRACTORS
        self.cfg = load_dataset_sources(sources_path)
        self.sources = sorted(self.cfg["sources"], key=lambda c: int(c["id"]))
        self.id_to_index = {int(c["id"]): idx for idx, c in enumerate(self.sources)}
        self.class_embeds, self.neg_embeds, self.class_neg_embeds = self._build_text_embeddings()

    def _encode_prompts(self, prompts: list[str]):
        torch = self._torch
        tokens = self.tokenizer(prompts).to(self.device)
        with torch.no_grad():
            feat = self.model.encode_text(tokens)
            feat = feat / feat.norm(dim=-1, keepdim=True)
        return feat

    def _build_text_embeddings(self):
        torch = self._torch
        cls_vectors = []
        class_neg_embeds: dict[int, Any] = {}
        for idx, cls in enumerate(self.sources):
            prompts = cls.get("clip_prompts") or [f"a photo of fresh raw {cls['name_vi']}"]
            feats = self._encode_prompts(prompts)
            mean_feat = feats.mean(dim=0, keepdim=True)
            mean_feat = mean_feat / mean_feat.norm(dim=-1, keepdim=True)
            cls_vectors.append(mean_feat)

            cls_neg_prompts = cls.get("negative_prompts") or []
            if cls_neg_prompts:
                class_neg_embeds[idx] = self._encode_prompts(cls_neg_prompts)

        class_embeds = torch.cat(cls_vectors, dim=0)

        neg_prompts = [p for _, p in self.neg_distractors]
        neg_embeds = self._encode_prompts(neg_prompts)
        return class_embeds, neg_embeds, class_neg_embeds

    def score_batch(
        self,
        image_paths: list[Path],
        target_class_id: int,
        min_target_sim: float = 0.22,
        neg_margin: float = -0.01,
        other_margin: float = 0.02,
    ) -> list[tuple[bool, str, dict[str, Any]]]:
        """Chấm điểm 1 batch ảnh đối với lớp mục tiêu và trả về (hợp_lệ, lý_do, metrics)."""
        torch = self._torch
        target_idx = self.id_to_index[target_class_id]

        tensors = []
        valid_positions = []
        results: list[tuple[bool, str, dict[str, Any]]] = [
            (False, "unreadable_image", {}) for _ in image_paths
        ]

        for pos, path in enumerate(image_paths):
            try:
                with Image.open(path) as img:
                    tensors.append(self.preprocess(img.convert("RGB")))
                    valid_positions.append(pos)
            except Exception as exc:
                results[pos] = (False, f"unreadable:{exc}", {})

        if not tensors:
            return results

        batch = torch.stack(tensors).to(self.device)
        cls_neg_tensor = self.class_neg_embeds.get(target_idx)
        with torch.no_grad():
            img_feats = self.model.encode_image(batch)
            img_feats = img_feats / img_feats.norm(dim=-1, keepdim=True)
            cls_sims = (img_feats @ self.class_embeds.T).cpu().tolist()
            neg_sims = (img_feats @ self.neg_embeds.T).cpu().tolist()
            cls_neg_sims = (
                (img_feats @ cls_neg_tensor.T).cpu().tolist()
                if cls_neg_tensor is not None
                else None
            )

        for b_idx, orig_pos in enumerate(valid_positions):
            c_row = cls_sims[b_idx]
            n_row = neg_sims[b_idx]

            target_sim = float(c_row[target_idx])
            best_neg_idx = max(range(len(n_row)), key=lambda i: n_row[i])
            best_neg_sim = float(n_row[best_neg_idx])
            best_neg_tag = self.neg_distractors[best_neg_idx][0]

            if cls_neg_sims is not None:
                cn_row = cls_neg_sims[b_idx]
                best_cn_sim = max(float(v) for v in cn_row)
                if best_cn_sim > best_neg_sim:
                    best_neg_sim = best_cn_sim
                    best_neg_tag = f"class_confuser_{self.sources[target_idx]['slug']}"

            other_indices = [i for i in range(len(c_row)) if i != target_idx]
            best_other_idx = max(other_indices, key=lambda i: c_row[i])
            best_other_sim = float(c_row[best_other_idx])
            best_other_name = self.sources[best_other_idx]["name_vi"]

            metrics = {
                "target_sim": round(target_sim, 4),
                "best_neg_tag": best_neg_tag,
                "best_neg_sim": round(best_neg_sim, 4),
                "best_other_name": best_other_name,
                "best_other_sim": round(best_other_sim, 4),
            }

            if target_sim < min_target_sim:
                results[orig_pos] = (False, "low_semantic_similarity", metrics)
            elif best_neg_sim > (target_sim + neg_margin):
                results[orig_pos] = (False, f"negative_{best_neg_tag}", metrics)
            elif best_other_sim > (target_sim + other_margin):
                results[orig_pos] = (False, f"wrong_class_{self.sources[best_other_idx]['slug']}", metrics)
            else:
                results[orig_pos] = (True, "ok", metrics)

        return results


def filter_raw_dataset_semantically(
    raw_dir: Path,
    apply_changes: bool = False,
    batch_size: int = 24,
    rejected_dir: Path | None = None,
    sources_path: Path | None = None,
    mode: str = "ingredient",
) -> dict[str, Any]:
    """Quét toàn bộ thư mục raw_dir bằng CLIP và lọc các ảnh sai/không liên quan."""
    sem_filter = SemanticIngredientFilter(sources_path=sources_path, mode=mode)
    rej_root = rejected_dir or (raw_dir.parent / "_rejected_semantic")

    kept_per_class: dict[str, int] = {}
    rejected_per_class: dict[str, int] = {}
    reason_counts: dict[str, int] = {}

    for cls in sem_filter.sources:
        slug = cls["slug"]
        cid = int(cls["id"])
        cls_dir = raw_dir / slug
        if not cls_dir.exists():
            kept_per_class[cls["name_vi"]] = 0
            rejected_per_class[cls["name_vi"]] = 0
            continue

        img_paths = sorted(
            p for p in cls_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )

        kept = 0
        rejected = 0
        for i in range(0, len(img_paths), batch_size):
            batch_paths = img_paths[i : i + batch_size]
            scored = sem_filter.score_batch(batch_paths, target_class_id=cid)
            for path, (ok, reason, _) in zip(batch_paths, scored):
                if ok:
                    kept += 1
                    continue
                rejected += 1
                reason_counts[reason] = reason_counts.get(reason, 0) + 1
                if apply_changes:
                    dest = rej_root / reason / slug
                    dest.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(path), str(dest / path.name))
                    txt_path = path.with_suffix(".txt")
                    if txt_path.exists():
                        shutil.move(str(txt_path), str(dest / txt_path.name))

        kept_per_class[cls["name_vi"]] = kept
        rejected_per_class[cls["name_vi"]] = rejected
        print(
            f"  [CLIP {cid + 1:02d}/{len(sem_filter.sources)}] {cls['name_vi']}: giữ {kept}, loại {rejected}",
            flush=True,
        )

    return {
        "status": "success",
        "apply_changes": apply_changes,
        "total_kept": sum(kept_per_class.values()),
        "total_rejected": sum(rejected_per_class.values()),
        "reason_counts": reason_counts,
        "kept_per_class": kept_per_class,
        "rejected_per_class": rejected_per_class,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Rà soát và lọc ảnh sai ngữ nghĩa bằng CLIP")
    parser.add_argument("--raw-dir", type=Path, default=PROJECT_ROOT / "dataset" / "raw")
    parser.add_argument("--sources", type=Path, default=None, help="Đường dẫn file *_sources.json")
    parser.add_argument("--mode", choices=["ingredient", "dish"], default="ingredient")
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--apply", action="store_true", help="Di chuyển ảnh không khớp vào _rejected_semantic")
    args = parser.parse_args()

    summary = filter_raw_dataset_semantically(
        raw_dir=args.raw_dir,
        apply_changes=args.apply,
        batch_size=args.batch_size,
        sources_path=args.sources,
        mode=args.mode,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
