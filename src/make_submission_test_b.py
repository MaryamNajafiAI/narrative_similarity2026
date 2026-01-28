#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
make_submission_test_b.py

Given:
  - a trained SentenceTransformer model (Stage-1 or Stage-2)
  - an unlabeled Track-B test file (one JSONL per line with field "text")

Produce:
  - track_b.npy  (default)  containing a 2D NumPy array of embeddings
    shape = (num_stories, embedding_dim), 10 <= dim <= 8192
  - optionally track_b.jsonl with {"text": ..., "embedding": [...]} for inspection

The scoring script you showed will:
  - read /app/input/ref/track_b.jsonl for the texts,
  - read /app/input/res/track_b.npy (or track_b.jsonl),
  - normalize embeddings and evaluate Track A accuracy via cosine similarity.
"""

import argparse
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--model_path",
        type=str,
        default="/home/maryam_najafi/narrative_similarity2026/assets/mvne_stage2",
        help="Path to the trained SentenceTransformer (e.g. stage1_e5 or mvne_stage2).",
    )
    ap.add_argument(
        "--test_track_b",
        type=str,
        default="/home/maryam_najafi/narrative_similarity2026/data/test_track_b.jsonl",
        help="Path to unlabeled Track-B test file (e.g. test_track_b.jsonl).",
    )
    ap.add_argument(
        "--output_npy",
        type=str,
        default="/home/maryam_najafi/narrative_similarity2026/output/test/track_b.npy",
        help="Where to write the .npy embedding matrix (default: track_b.npy).",
    )
    ap.add_argument(
        "--output_jsonl",
        type=str,
        default="/home/maryam_najafi/narrative_similarity2026/output/test/track_b.jsonl",
        help="Optional: also write a JSONL (e.g. track_b.jsonl) with text + embedding list.",
    )
    args = ap.parse_args()

    print(f"[Track B] Loading model from {args.model_path}")
    model = SentenceTransformer(args.model_path)

    print(f"[Track B] Reading test stories from {args.test_track_b}")
    df = pd.read_json(args.test_track_b, lines=True)

    if "text" not in df.columns:
        raise ValueError(f"Missing required column 'text' in {args.test_track_b}")

    texts = df["text"].tolist()
    print(f"[Track B] Number of stories: {len(texts)}")

    print("[Track B] Encoding texts")
    embs = model.encode(
        texts,
        convert_to_numpy=True,
        show_progress_bar=True,
        normalize_embeddings=False,  # scorer will re-normalize anyway
    )

    # Check embedding size matches competition rules (10–8192)
    dim = embs.shape[-1]
    if dim < 10 or dim > 8192:
        raise ValueError(
            f"Embedding dim {dim} is outside allowed range [10, 8192]."
        )

    print(f"[Track B] Embedding matrix shape: {embs.shape}")
    print(f"[Track B] Saving embeddings to {args.output_npy}")
    np.save(args.output_npy, embs)

    # Optional JSONL with explicit vectors
    if args.output_jsonl:
        print(f"[Track B] Also writing JSONL embeddings to {args.output_jsonl}")
        out_df = pd.DataFrame(
            {
                "text": texts,
                "embedding": [vec.tolist() for vec in embs],
            }
        )
        out_df.to_json(
            args.output_jsonl,
            orient="records",
            lines=True,
            force_ascii=False,
        )

    print("[Track B] Done.")


if __name__ == "__main__":
    main()
