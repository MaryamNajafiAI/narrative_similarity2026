import argparse
from typing import List

from torch.utils.data import DataLoader
from sentence_transformers import SentenceTransformer, InputExample, losses
from data_utils import read_jsonl
from narrative_multiview_model import fuse_views


def build_examples_from_multiview(path: str) -> List[InputExample]:
    triples = read_jsonl(path)
    examples: List[InputExample] = []

    for ex in triples:
        is_a_closer = bool(ex.get("text_a_is_closer", True))
        pos_prefix = "text_a" if is_a_closer else "text_b"

        anchor_fused = fuse_views(
            ex.get("anchor_text", ""),
            ex.get("anchor_theme", ""),
            ex.get("anchor_events", ""),
            ex.get("anchor_outcome", ""),
        )
        pos_fused = fuse_views(
            ex.get(pos_prefix, ""),
            ex.get(f"{pos_prefix}_theme", ""),
            ex.get(f"{pos_prefix}_events", ""),
            ex.get(f"{pos_prefix}_outcome", ""),
        )

        anchor_text_only = fuse_views(ex.get("anchor_text", ""), "", "", "")
        pos_text_only = fuse_views(ex.get(pos_prefix, ""), "", "", "")

        for t1, t2 in [
            (anchor_fused, pos_fused),
            (anchor_fused, anchor_text_only),
            (pos_fused, pos_text_only),
        ]:
            examples.append(InputExample(texts=[t1, t2]))

    return examples


def build_examples_from_synthetic_contrastive(path: str) -> List[InputExample]:
    from data_utils import read_jsonl as _read

    rows = _read(path)
    examples: List[InputExample] = []
    for ex in rows:
        anchor = ex.get("anchor_story", "")
        similar = ex.get("similar_story", "")
        if not anchor or not similar:
            continue
        examples.append(InputExample(texts=[anchor, similar]))
    return examples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_model", type=str, default="/home/maryam_najafi/narrative_similarity2026/output/stage1_e5")
    ap.add_argument("--train_multiview", type=str, default="/home/maryam_najafi/narrative_similarity2026/data/train_track_a_multiview.jsonl")
    ap.add_argument("--synthetic_contrastive", type=str, default="/home/maryam_najafi/narrative_similarity2026/data/synthetic_data_for_contrastive_learning.jsonl")
    ap.add_argument("--output_dir", type=str, default = "/home/maryam_najafi/narrative_similarity2026/assets/mvne_stage2")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=10)
    args = ap.parse_args()

    print(f"[train_multiview_embed] Loading base model: {args.base_model}")
    model = SentenceTransformer(args.base_model)

    mv_examples = build_examples_from_multiview(args.train_multiview)
    print(f"[train_multiview_embed] Multi-view examples: {len(mv_examples)}")

    all_examples: List[InputExample] = mv_examples

    if args.synthetic_contrastive:
        sc_examples = build_examples_from_synthetic_contrastive(args.synthetic_contrastive)
        print(f"[train_multiview_embed] Synthetic contrastive examples: {len(sc_examples)}")
        all_examples.extend(sc_examples)

    train_loader = DataLoader(all_examples, shuffle=True, batch_size=args.batch_size)
    train_loss = losses.MultipleNegativesRankingLoss(model=model)
    warmup_steps = int(len(train_loader) * args.epochs * 0.1)

    model.fit(
        train_objectives=[(train_loader, train_loss)],
        epochs=args.epochs,
        warmup_steps=warmup_steps,
        show_progress_bar=True,
        output_path=args.output_dir,
    )

    print(f"[train_multiview_embed] Saved model to {args.output_dir}")


if __name__ == "__main__":
    main()
