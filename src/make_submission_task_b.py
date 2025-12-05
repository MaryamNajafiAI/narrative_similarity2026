#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
make_submission_task_b_mvne.py

Use the Stage-2 multi-view SentenceTransformer (trained by train_multiview_embed.py)
to produce Track B embeddings.

Input (Track B-style JSONL):
    {
      "text": "...",
      # optionally, if you later add multiview:
      # "theme": "...",
      # "events": "...",
      # "outcome": "..."
    }

Output:
    - A NumPy file with embeddings (default: output/track_b.npy),
      where the i-th row corresponds to the i-th line in the input.

Optional:
    - If you provide --dev_track_a, we compute dev accuracy by
      loading that file and comparing cosine similarities like the
      baseline: cos(anchor, A) vs cos(anchor, B).
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer

from data_utils import read_jsonl
from narrative_multiview_model import fuse_views


def _get_multiview_b(ex: Dict) -> (str, str, str, str):
    """
    Extract multi-view fields for a Track B item.

    Expected fields:
      - base text:  ex["text"]
      - optional views:
          ex["theme"] or ex["text_theme"]
          ex["events"] or ex["text_events"]
          ex["outcome"] or ex["text_outcome"]

    If no theme/events/outcome exist, we just pass empty strings and let
    fuse_views fall back to a text-only representation.
    """
    base = ex.get("text", "") or ""

    theme = ex.get("theme", "") or ex.get("text_theme", "") or ""
    events = ex.get("events", "") or ex.get("text_events", "") or ""
    outcome = ex.get("outcome", "") or ex.get("text_outcome", "") or ""

    return base, theme, events, outcome


def evaluate_dev_track_a(dev_track_a_path: str, embedding_lookup: Dict[str, torch.Tensor]) -> Optional[float]:
    """
    Evaluate Track B embeddings on dev Track A triples, as in the baseline:
      - Look up embeddings by raw story text (same strings as in dev_track_b).
      - Compute cos(anchor, A) vs cos(anchor, B).
      - Compare with text_a_is_closer.

    NOTE: This assumes that all anchor_text/text_a/text_b strings in dev_track_a
    appear exactly as "text" in the Track B JSONL you embedded.
    """
    triples = read_jsonl(dev_track_a_path)
    total = 0
    correct = 0

    missing = 0

    for ex in triples:
        anchor_txt = ex.get("anchor_text", "")
        text_a_txt = ex.get("text_a", "")
        text_b_txt = ex.get("text_b", "")

        if not anchor_txt or not text_a_txt or not text_b_txt:
            continue

        # All lookups are by the raw text, as in the baseline.
        try:
            anchor_emb = embedding_lookup[anchor_txt]
            a_emb = embedding_lookup[text_a_txt]
            b_emb = embedding_lookup[text_b_txt]
        except KeyError:
            missing += 1
            continue

        with torch.no_grad():
            sim_a = F.cosine_similarity(anchor_emb.unsqueeze(0), a_emb.unsqueeze(0)).item()
            sim_b = F.cosine_similarity(anchor_emb.unsqueeze(0), b_emb.unsqueeze(0)).item()

        pred = sim_a > sim_b
        gold = bool(ex.get("text_a_is_closer", True))

        total += 1
        if pred == gold:
            correct += 1

    if total == 0:
        print("[make_submission_task_b_mvne] No usable triples found for dev evaluation.")
        return None

    acc = correct / total
    print(
        f"[make_submission_task_b_mvne] Dev accuracy: {acc:.4f} "
        f"(used {total} triples, {missing} had missing texts in embedding_lookup)"
    )
    return acc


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
        "--input_track_b",
        type=str,
        default="/home/maryam_najafi/narrative_similarity2026/data/dev_data/dev_track_b.jsonl",
        help="Track B-style JSONL file (with 'text' field, and optionally theme/events/outcome).",
    )
    ap.add_argument(
        "--output_npy",
        type=str,
        default="/home/maryam_najafi/narrative_similarity2026/output/track_b.npy",
        help="Where to save the NumPy embeddings file.",
    )
    ap.add_argument(
        "--dev_track_a",
        type=str,
        default="",
        help="Optional dev Track A JSONL for local evaluation (anchor_text/text_a/text_b).",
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
        help="Batch size for encoding.",
    )
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[make_submission_task_b_mvne] Using device: {device}")

    # 1) Load the multi-view Stage-2 model
    print(f"[make_submission_task_b_mvne] Loading model from {args.model_dir}")
    model = SentenceTransformer(args.model_dir, device=args.device)
    model.eval()

    # 2) Read Track B data
    rows = read_jsonl(args.input_track_b)
    print(f"[make_submission_task_b_mvne] Loaded {len(rows)} items from {args.input_track_b}")

    # 3) Build lists:
    #    - original_texts (exact 'text' field, for lookup & ordering)
    #    - fused_texts (for encoding)
    original_texts: List[str] = []
    fused_texts: List[str] = []

    for ex in rows:
        base, theme, events, outcome = _get_multiview_b(ex)
        original_texts.append(base)

        fused = fuse_views(
            base or "",
            theme or "",
            events or "",
            outcome or "",
        )
        fused_texts.append(fused)

    print(f"[make_submission_task_b_mvne] Encoding {len(fused_texts)} fused texts with multi-view model...")

    with torch.no_grad():
        emb_tensor = model.encode(
            fused_texts,
            batch_size=args.batch_size,
            show_progress_bar=True,
            convert_to_tensor=True,
            device=args.device,
        )

    # Move to CPU and convert to numpy
    emb_tensor = emb_tensor.cpu()
    embeddings = emb_tensor.numpy()  # shape (N, D)

    print(f"[make_submission_task_b_mvne] Embeddings shape: {embeddings.shape}")

    # 4) Save embeddings as .npy in the same order as input
    out_path = Path(args.output_npy)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(out_path), embeddings)
    print(f"[make_submission_task_b_mvne] Saved Track B embeddings to {out_path}")

    # 5) Build embedding_lookup for optional dev evaluation
    embedding_lookup: Dict[str, torch.Tensor] = {}
    for txt, emb in zip(original_texts, emb_tensor):
        # if the same text appears multiple times, later ones will overwrite.
        # that's okay because they are the same embedding anyway.
        embedding_lookup[txt] = emb

    # 6) Optional dev evaluation on Track A triples
    if args.dev_track_a:
        dev_path = args.dev_track_a
        if Path(dev_path).exists():
            evaluate_dev_track_a(dev_path, embedding_lookup)
        else:
            print(f"[make_submission_task_b_mvne] dev_track_a '{dev_path}' does not exist, skipping eval.")
    else:
        print("[make_submission_task_b_mvne] No dev_track_a provided, skipping eval.")


if __name__ == "__main__":
    main()
