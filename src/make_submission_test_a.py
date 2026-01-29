#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
make_submission_test_a.py

Given:
  - a trained SentenceTransformer model (Stage-1 or Stage-2)
  - an unlabeled test file in Track-A format (anchor_text, text_a, text_b)

Produce:
  - track_a.jsonl containing one boolean field: text_a_is_closer

This file can be zipped (together with track_b.npy or track_b.jsonl)
and submitted to CodaBench. The scoring script you showed will read
track_a.jsonl from /app/input/res and compute accuracy against /app/input/ref/track_a.jsonl.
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
        default="/home/maryam_najafi/narrative_similarity2026/assets/Alibaba",
        help="Path to the trained SentenceTransformer (e.g. stage1_e5 or mvne_stage2).",
    )
    ap.add_argument(
        "--test_track_a",
        type=str,
        default="/home/maryam_najafi/narrative_similarity2026/data/test_track_a.jsonl",
        help="Path to unlabeled Track-A test file (e.g. test_track_a.jsonl).",
    )
    ap.add_argument(
        "--output_path",
        type=str,
        default="/home/maryam_najafi/narrative_similarity2026/output/test/alibabatrack_a.jsonl",
        help="Where to write the submission file (default: track_a.jsonl).",
    )
    args = ap.parse_args()

    print(f"[Track A] Loading model from {args.model_path}")
    model = SentenceTransformer(args.model_path, trust_remote_code=True)

    print(f"[Track A] Reading test triples from {args.test_track_a}")
    df = pd.read_json(args.test_track_a, lines=True)

    # Sanity check: required columns
    for col in ["anchor_text", "text_a", "text_b"]:
        if col not in df.columns:
            raise ValueError(f"Missing required column '{col}' in {args.test_track_a}")

    anchor_texts = df["anchor_text"].tolist()
    text_a = df["text_a"].tolist()
    text_b = df["text_b"].tolist()

    print("[Track A] Encoding anchor_text")
    emb_anchor = model.encode(
        anchor_texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    print("[Track A] Encoding text_a")
    emb_a = model.encode(
        text_a,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    print("[Track A] Encoding text_b")
    emb_b = model.encode(
        text_b,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    # Cosine similarity for normalized embeddings = dot product
    sim_a = np.sum(emb_anchor * emb_a, axis=1)
    sim_b = np.sum(emb_anchor * emb_b, axis=1)

    preds = sim_a > sim_b  # boolean array

    # Build submission DataFrame: scorer only uses text_a_is_closer
    out_df = pd.DataFrame({"text_a_is_closer": preds.astype(bool)})
    assert len(out_df) == len(df), "Prediction length mismatch with test file."

    print(f"[Track A] Writing predictions to {args.output_path}")
    out_df.to_json(
        args.output_path,
        orient="records",
        lines=True,
        force_ascii=False,
    )
    print("[Track A] Done.")


if __name__ == "__main__":
    main()
