import argparse
import logging
from typing import List, Optional

import numpy as np
from torch.utils.data import DataLoader
from sentence_transformers import SentenceTransformer, InputExample, losses

from data_utils import read_jsonl


def setup_logging(log_file: Optional[str] = None, level: str = "INFO"):
    """Configure logging to stdout and optional file."""
    logger = logging.getLogger("train_stage1_text")
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.handlers.clear()

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    if log_file:
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    return logger


def build_examples_from_synthetic_contrastive(path: str, logger: logging.Logger) -> List[InputExample]:
    rows = read_jsonl(path)
    logger.info(f"[data] synthetic_contrastive: loaded {len(rows)} triples from {path}")
    examples: List[InputExample] = []
    for ex in rows:
        anchor = ex.get("anchor_story", "")
        similar = ex.get("similar_story", "")
        if not anchor or not similar:
            continue
        examples.append(InputExample(texts=[anchor, similar]))
        examples.append(InputExample(texts=[similar, anchor]))
    logger.info(f"[data] synthetic_contrastive: built {len(examples)} pairs")
    return examples


def build_examples_from_track_a_like(path: str, logger: logging.Logger, tag: str) -> List[InputExample]:
    rows = read_jsonl(path)
    logger.info(f"[data] {tag}: loaded {len(rows)} triples from {path}")
    examples: List[InputExample] = []
    skipped = 0
    for ex in rows:
        anchor = ex.get("anchor_text", "")
        ta = ex.get("text_a", "")
        tb = ex.get("text_b", "")
        label = ex.get("text_a_is_closer", True)
        if not anchor or not ta or not tb:
            skipped += 1
            continue
        pos = ta if label else tb
        examples.append(InputExample(texts=[anchor, pos]))
        examples.append(InputExample(texts=[pos, anchor]))
    if skipped:
        logger.warning(f"[data] {tag}: skipped {skipped} malformed triples")
    logger.info(f"[data] {tag}: built {len(examples)} pairs")
    return examples


def evaluate_track_a(model: SentenceTransformer, path: str, logger: logging.Logger, split_name: str) -> float:
    """Text-only evaluation on a Track-A style file."""
    rows = read_jsonl(path)
    if not rows:
        logger.warning(f"[eval] {split_name}: no rows found at {path}")
        return float("nan")

    anchor = [r["anchor_text"] for r in rows]
    a = [r["text_a"] for r in rows]
    b = [r["text_b"] for r in rows]

    emb_anchor = model.encode(anchor, convert_to_numpy=True, normalize_embeddings=True)
    emb_a = model.encode(a, convert_to_numpy=True, normalize_embeddings=True)
    emb_b = model.encode(b, convert_to_numpy=True, normalize_embeddings=True)

    sim_a = np.sum(emb_anchor * emb_a, axis=1)
    sim_b = np.sum(emb_anchor * emb_b, axis=1)

    preds = sim_a > sim_b
    gold = np.array([bool(r["text_a_is_closer"]) for r in rows])

    acc = (preds == gold).mean()
    num_a = preds.sum()
    num_b = len(preds) - num_a

    logger.info(
        f"[eval] {split_name}: accuracy={acc:.4f}  "
        f"(n={len(rows)}, A-closer preds={num_a}, B-closer preds={num_b})"
    )
    return float(acc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_model", type=str, default="Alibaba-NLP/gte-large-en-v1.5")
    # BAAI/bge-large-en-v1.5"
    ap.add_argument(
        "--synthetic_contrastive",
        type=str,
        default="/home/maryam_najafi/narrative_similarity2026/data/synthetic_data_for_contrastive_learning.jsonl",
    )
    ap.add_argument(
        "--synthetic_classification",
        type=str,
        default="/home/maryam_najafi/narrative_similarity2026/data/synthetic_data_for_classification.jsonl",
    )
    ap.add_argument(
        "--dev_track_a",
        type=str,
        default="/home/maryam_najafi/narrative_similarity2026/data/dev_data/dev_track_a.jsonl",
    )
    ap.add_argument(
        "--sample_track_a",
        type=str,
        default="/home/maryam_najafi/narrative_similarity2026/data/sample_data/sample_track_a.jsonl",
    )
    ap.add_argument(
        "--output_dir",
        type=str,
        default="/home/maryam_najafi/narrative_similarity2026/assets/Alibaba",
    )
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument(
        "--log_file",
        type=str,
        default="/home/maryam_najafi/narrative_similarity2026/assets/Alibabalog.txt",
        help="Optional path to a log file. If not set, logs only to stdout.",
    )
    args = ap.parse_args()

    logger = setup_logging(args.log_file)
    logger.info("========== Stage 1 Text-Only Contrastive Training ==========")
    logger.info(f"Base model        : {args.base_model}")
    logger.info(f"Synthetic contrast: {args.synthetic_contrastive}")
    logger.info(f"Synthetic class   : {args.synthetic_classification}")
    logger.info(f"Dev track A       : {args.dev_track_a}")
    logger.info(f"Sample track A    : {args.sample_track_a}")
    logger.info(f"Output dir        : {args.output_dir}")
    logger.info(f"Batch size        : {args.batch_size}")
    logger.info(f"Epochs            : {args.epochs}")

    logger.info("[model] Loading base model...")
    model = SentenceTransformer(args.base_model, trust_remote_code=True)
    # --------- Build training pairs ----------
    examples: List[InputExample] = []
    examples.extend(
        build_examples_from_synthetic_contrastive(args.synthetic_contrastive, logger)
    )
    examples.extend(
        build_examples_from_track_a_like(
            args.synthetic_classification, logger, tag="synthetic_classification"
        )
    )
    examples.extend(
        build_examples_from_track_a_like(args.dev_track_a, logger, tag="dev_track_a")
    )
    examples.extend(
        build_examples_from_track_a_like(
            args.sample_track_a, logger, tag="sample_track_a"
        )
    )

    if not examples:
        logger.error("No training examples assembled. Exiting.")
        raise SystemExit(1)

    logger.info(f"[data] TOTAL training pairs: {len(examples)}")

    train_loader = DataLoader(examples, shuffle=True, batch_size=args.batch_size)
    train_loss = losses.MultipleNegativesRankingLoss(model=model)
    warmup_steps = int(len(train_loader) * args.epochs * 0.1)
    logger.info(
        f"[train] Num batches per epoch: {len(train_loader)}, "
        f"warmup_steps: {warmup_steps}"
    )

    # --------- Baseline evaluation BEFORE training ----------
    logger.info("[eval] Baseline evaluation with the base model (before training):")
    _ = evaluate_track_a(model, args.dev_track_a, logger, split_name="dev_track_a")
    _ = evaluate_track_a(model, args.sample_track_a, logger, split_name="sample_track_a")

    # --------- Training loop with per-epoch eval ----------
    for epoch in range(1, args.epochs + 1):
        logger.info(f"[train] ===== Epoch {epoch}/{args.epochs} =====")
        # We call fit() for one epoch at a time so we can eval between epochs.
        model.fit(
            train_objectives=[(train_loader, train_loss)],
            epochs=10,
            warmup_steps=warmup_steps,
            show_progress_bar=True,
            output_path=None,  # don't overwrite yet
        )

        logger.info(f"[train] Finished epoch {epoch}, running evaluation...")
        dev_acc = evaluate_track_a(model, args.dev_track_a, logger, "dev_track_a")
        sample_acc = evaluate_track_a(model, args.sample_track_a, logger, "sample_track_a")
        logger.info(
            f"[train] Epoch {epoch} summary: dev_acc={dev_acc:.4f}, "
            f"sample_acc={sample_acc:.4f}"
        )

    # --------- Final save + final eval ----------
    logger.info(f"[model] Saving fine-tuned model to {args.output_dir}")
    model.save(args.output_dir)

    logger.info("[eval] Final evaluation after training:")
    _ = evaluate_track_a(model, args.dev_track_a, logger, split_name="dev_track_a")
    _ = evaluate_track_a(model, args.sample_track_a, logger, split_name="sample_track_a")

    logger.info("========== Training complete ==========")


if __name__ == "__main__":
    main()
