#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
make_submission_task_a.py

Use the Stage-2 multi-view SentenceTransformer (trained by train_multiview_embed.py)
to produce Track A predictions.

Output file:
    track_a.jsonl  (one JSON object per line)
    with field "text_a_is_closer": bool
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer

from data_utils import read_jsonl
from narrative_multiview_model import fuse_views


def write_jsonl(rows: List[Dict], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for ex in rows:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")


def _get_multiview(ex: Dict, prefix: str) -> str:
    """
    Build fused multi-view text for a given story (anchor/text_a/text_b).

    Expected fields:
      - anchor_text, text_a, text_b
      - optional *_theme, *_events, *_outcome (or *_text_theme, etc.)
    """
    if prefix == "anchor":
        base_text = ex.get("anchor_text", "") or ""
        base_key = "anchor"
    else:
        base_text = ex.get(prefix, "") or ""
        base_key = prefix

    theme = (
        ex.get(f"{base_key}_theme", "")
        or ex.get(f"{base_key}_text_theme", "")
        or ""
    )
    events = (
        ex.get(f"{base_key}_events", "")
        or ex.get(f"{base_key}_text_events", "")
        or ""
    )
    outcome = (
        ex.get(f"{base_key}_outcome", "")
        or ex.get(f"{base_key}_text_outcome", "")
        or ""
    )

    fused = fuse_views(
        base_text,
        theme,
        events,
        outcome,
    )
    return fused


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--model_dir",
        type=str,
        default="/home/maryam_najafi/narrative_similarity2026/output/newstage1_e5",
        help="Directory of the fine-tuned multi-view SentenceTransformer.",
    )
    ap.add_argument(
        "--input_track_a",
        type=str,
        default="/home/maryam_najafi/narrative_similarity2026/data/dev_data/dev_track_a.jsonl",
        help="Track A-style JSONL file (anchor_text, text_a, text_b...).",
    )
    ap.add_argument(
        "--output_path",
        type=str,
        default="/home/maryam_najafi/narrative_similarity2026/output/track_a.jsonl",
        help="Where to write Codabench-ready track_a.jsonl.",
    )
    ap.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to use (cuda or cpu).",
    )
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[make_submission_task_a] Using device: {device}")

    print(f"[make_submission_task_a] Loading model from {args.model_dir}")
    model = SentenceTransformer(args.model_dir, device=args.device)
    model.eval()

    triples = read_jsonl(args.input_track_a)
    print(f"[make_submission_task_a] Loaded {len(triples)} triples from {args.input_track_a}")

    num_with_gold = 0
    num_correct = 0

    for idx, ex in enumerate(triples):
        anchor_fused = _get_multiview(ex, "anchor")
        text_a_fused = _get_multiview(ex, "text_a")
        text_b_fused = _get_multiview(ex, "text_b")

        with torch.no_grad():
            embs = model.encode(
                [anchor_fused, text_a_fused, text_b_fused],
                convert_to_tensor=True,
                device=args.device,
                show_progress_bar=False,
            )

        z_anchor = embs[0:1]
        z_a = embs[1:2]
        z_b = embs[2:3]

        sim_a = F.cosine_similarity(z_anchor, z_a).item()
        sim_b = F.cosine_similarity(z_anchor, z_b).item()
        pred = sim_a > sim_b

        # Required field for submission:
        ex["text_a_is_closer"] = bool(pred)

        # Optional local accuracy if gold is present
        if "text_a_is_closer" in ex and isinstance(ex["text_a_is_closer"], bool):
            num_with_gold += 1
            if pred == ex["text_a_is_closer"]:
                num_correct += 1

        if (idx + 1) % 50 == 0:
            print(
                f"[make_submission_task_a] Processed {idx + 1}/{len(triples)}; "
                f"sim_a={sim_a:.4f}, sim_b={sim_b:.4f}"
            )

    out_path = Path(args.output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(triples, str(out_path))
    print(f"[make_submission_task_a] Wrote predictions to {out_path}")

    if num_with_gold > 0:
        acc = num_correct / num_with_gold
        print(f"[make_submission_task_a] Local dev accuracy: {acc:.4f}")


if __name__ == "__main__":
    main()
