#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
make_submission_task_a_mvne.py

Use the Stage-2 multi-view SentenceTransformer (trained by train_multiview_embed.py)
to produce Track A predictions.

For each triple:
  - anchor_text (+ optional theme/events/outcome)
  - text_a (+ optional theme/events/outcome)
  - text_b (+ optional theme/events/outcome)

we:
  1) build fused multi-view texts via `fuse_views`,
  2) encode them with the Stage-2 model,
  3) compare cosine(anchor, A) vs cosine(anchor, B),
  4) set `text_a_is_closer` accordingly.

The output JSONL is ready to upload as track_a.jsonl.

If the input already has `text_a_is_closer` (e.g. dev file),
we also print accuracy for sanity-checking.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer

from data_utils import read_jsonl
from narrative_multiview_model import fuse_views


def write_jsonl(rows: List[Dict], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for ex in rows:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")


def _get_multiview(
    ex: Dict,
    prefix: str,
) -> str:
    """
    Build fused multi-view text for a given story (anchor/text_a/text_b).

    We expect fields like:
      anchor_text, anchor_theme, anchor_events, anchor_outcome
      text_a, text_a_theme, text_a_events, text_a_outcome
      text_b, text_b_theme, text_b_events, text_b_outcome

    But if *_theme/events/outcome are missing, we pass empty strings
    and let fuse_views fall back to just the base text.
    """
    if prefix == "anchor":
        base_text = ex.get("anchor_text", "")
    else:
        base_text = ex.get(prefix, "")

    theme = ex.get(f"{prefix}_theme", "") or ex.get(f"{prefix}_text_theme", "")
    events = ex.get(f"{prefix}_events", "") or ex.get(f"{prefix}_text_events", "")
    outcome = ex.get(f"{prefix}_outcome", "") or ex.get(f"{prefix}_text_outcome", "")

    fused = fuse_views(
        base_text or "",
        theme or "",
        events or "",
        outcome or "",
    )
    return fused


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--model_dir",
        type=str,
        default="/home/maryam_najafi/narrative_similarity2026/assets/mvne_stage2",
        help="Directory of the fine-tuned multi-view SentenceTransformer "
             "(output_dir from train_multiview_embed.py).",
    )
    ap.add_argument(
        "--input_track_a",
        type=str,
        default="/home/maryam_najafi/narrative_similarity2026/data/dev_data/dev_track_a.jsonl",
        help="Track A-style JSONL file (anchor_text, text_a, text_b, "
             "optionally *_theme/_events/_outcome).",
    )
    ap.add_argument(
        "--output_path",
        type=str,
        default="/home/maryam_najafi/narrative_similarity2026/output/track_a.jsonl",
        help="Where to write Codabench-ready track_a.jsonl",
    )
    ap.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to use (cuda or cpu).",
    )
    ap.add_argument(
        "--batch_size",
        type=int,
        default=32,
        help="Batch size for encoding (we still encode triple-by-triple "
             "but this is kept for future batching if needed).",
    )
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[make_submission_task_a_mvne] Using device: {device}")

    # 1) Load Stage-2 multi-view model
    print(f"[make_submission_task_a_mvne] Loading multi-view model from {args.model_dir}")
    model = SentenceTransformer(args.model_dir, device=args.device)
    model.eval()

    # 2) Load triples
    triples = read_jsonl(args.input_track_a)
    print(f"[make_submission_task_a_mvne] Loaded {len(triples)} triples from {args.input_track_a}")

    num_with_gold = 0
    num_correct = 0

    # 3) Predict per triple
    for idx, ex in enumerate(triples):
        # Build fused multi-view texts
        anchor_fused = _get_multiview(ex, "anchor")
        text_a_fused = _get_multiview(ex, "text_a")
        text_b_fused = _get_multiview(ex, "text_b")

        # Encode 3 texts together (small triple, so this is cheap and simple)
        with torch.no_grad():
            embs = model.encode(
                [anchor_fused, text_a_fused, text_b_fused],
                convert_to_tensor=True,
                device=args.device,
                show_progress_bar=False,
            )  # (3, D)

        z_anchor = embs[0:1]  # (1, D)
        z_a = embs[1:2]
        z_b = embs[2:3]

        sim_a = F.cosine_similarity(z_anchor, z_a).item()
        sim_b = F.cosine_similarity(z_anchor, z_b).item()

        pred = sim_a > sim_b
        ex["predicted_text_a_is_closer"] = bool(pred)

        # If gold label exists, compute accuracy as a sanity check
        if "text_a_is_closer" in ex:
            try:
                gold = bool(ex["text_a_is_closer"])
                num_with_gold += 1
                if pred == gold:
                    num_correct += 1
            except Exception:
                pass

        if (idx + 1) % 50 == 0:
            print(
                f"[make_submission_task_a_mvne] Processed {idx + 1}/{len(triples)} "
                f"triples (sim_a={sim_a:.4f}, sim_b={sim_b:.4f})"
            )

    # 4) For submission, the field must be `text_a_is_closer`
    for ex in triples:
        # Overwrite or create the required field from our prediction
        ex["text_a_is_closer"] = bool(ex.get("predicted_text_a_is_closer", False))
        # Optionally drop the debug field if you don't want it in submission:
        ex.pop("predicted_text_a_is_closer", None)

    # 5) Write Codabench-ready JSONL
    out_path = Path(args.output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(triples, str(out_path))
    print(f"[make_submission_task_a_mvne] Wrote predictions to {out_path}")

    # 6) Print dev accuracy if gold labels were present
    if num_with_gold > 0:
        acc = num_correct / num_with_gold
        print(
            f"[make_submission_task_a_mvne] Dev accuracy on {num_with_gold} labeled triples: {acc:.4f}"
        )
    else:
        print("[make_submission_task_a_mvne] No gold labels found, skipped accuracy.")


if __name__ == "__main__":
    main()
