#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
make_submission_task_b.py

Use the Stage-2 multi-view SentenceTransformer to produce Track B embeddings.

Output:
    track_b.npy  (2D numpy array, shape [N, D])

The i-th row of track_b.npy must correspond exactly to the i-th line of
the official track_b.jsonl (ref file in Codabench).
"""

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from data_utils import read_jsonl
from narrative_multiview_model import fuse_views


def _get_multiview_b(ex: Dict) -> Tuple[str, str, str, str]:
    """
    Extract multi-view fields for a Track B item.

    Expected fields:
      - base text:  ex["text"]
      - optional views:
          ex["theme"] or ex["text_theme"]
          ex["events"] or ex["text_events"]
          ex["outcome"] or ex["text_outcome"]
    """
    base = ex.get("text", "") or ""

    theme = ex.get("theme", "") or ex.get("text_theme", "") or ""
    events = ex.get("events", "") or ex.get("text_events", "") or ""
    outcome = ex.get("outcome", "") or ex.get("text_outcome", "") or ""

    return base, theme, events, outcome


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--model_dir",
        type=str,
        default="/home/maryam_najafi/narrative_similarity2026/assets/mvne_stage2",
        help="Directory of the fine-tuned multi-view SentenceTransformer.",
    )
    ap.add_argument(
        "--input_track_b",
        type=str,
        default="/home/maryam_najafi/narrative_similarity2026/data/dev_data/dev_track_b.jsonl",
        help="Track B-style JSONL file (with 'text' field, optionally theme/events/outcome).",
    )
    ap.add_argument(
        "--output_npy",
        type=str,
        default="/home/maryam_najafi/narrative_similarity2026/output/track_b.npy",
        help="Where to save the NumPy embeddings file.",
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
    print(f"[make_submission_task_b] Using device: {device}")

    print(f"[make_submission_task_b] Loading model from {args.model_dir}")
    model = SentenceTransformer(args.model_dir, device=args.device)
    model.eval()

    rows = read_jsonl(args.input_track_b)
    print(f"[make_submission_task_b] Loaded {len(rows)} items from {args.input_track_b}")

    fused_texts: List[str] = []
    for ex in rows:
        base, theme, events, outcome = _get_multiview_b(ex)
        fused = fuse_views(
            base,
            theme,
            events,
            outcome,
        )
        fused_texts.append(fused)

    print(f"[make_submission_task_b] Encoding {len(fused_texts)} items...")
    with torch.no_grad():
        emb_tensor = model.encode(
            fused_texts,
            batch_size=args.batch_size,
            show_progress_bar=True,
            convert_to_tensor=True,
            device=args.device,
        )

    emb_tensor = emb_tensor.cpu()
    embs = emb_tensor.numpy()
    print(f"[make_submission_task_b] Embeddings shape: {embs.shape}")

    # Check dimension constraints (10–8192) to match Codabench rules
    dim = embs.shape[-1]
    if dim < 10 or dim > 8192:
        raise SystemExit(
            f"[make_submission_task_b] Illegal embedding size {dim}. "
            "Rules require 10 <= dim <= 8192."
        )

    out_path = Path(args.output_npy)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(out_path), embs)
    print(f"[make_submission_task_b] Saved Track B embeddings to {out_path}")


if __name__ == "__main__":
    main()
