import argparse
import logging
from typing import List, Optional

from torch.utils.data import DataLoader
from sentence_transformers import SentenceTransformer, InputExample, losses

from data_utils import read_jsonl
from narrative_multiview_model import fuse_views


def setup_logging(log_file: Optional[str] = None, level: str = "INFO") -> logging.Logger:
    logger = logging.getLogger("train_multiview_embed")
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


def build_examples_from_multiview(path: str, logger: logging.Logger, weight: int = 1) -> List[InputExample]:
    """
    Multi‑view training pairs from train_track_a_multiview*.jsonl.

    For each labeled triple we:
      - fuse (anchor + views) vs (positive + views)
      - fuse (anchor + views) vs (anchor text‑only)
      - fuse (positive + views) vs (positive text‑only)

    This encourages:
      (a) the multi‑view representation to match the positive story, and
      (b) consistency between text‑only and multi‑view encodings.
    """
    triples = read_jsonl(path)
    logger.info(f"[mv] Loaded {len(triples)} multiview triples from {path}")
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

        pairs = [
            (anchor_fused, pos_fused),
            (anchor_fused, anchor_text_only),
            (pos_fused, pos_text_only),
        ]
        for _ in range(weight):
            for t1, t2 in pairs:
                examples.append(InputExample(texts=[t1, t2]))

    logger.info(f"[mv] Built {len(examples)} multi‑view pairs (weight={weight})")
    return examples


def build_examples_from_synthetic_contrastive(
    path: str,
    logger: logging.Logger,
    weight: int = 1,
) -> List[InputExample]:
    """
    Synthetic contrastive stories (anchor_story, similar_story) without views.
    We treat these as simple text pairs to keep Stage‑2 in sync with Stage‑1.
    """
    rows = read_jsonl(path)
    logger.info(f"[syn] Loaded {len(rows)} synthetic contrastive rows from {path}")
    examples: List[InputExample] = []
    for ex in rows:
        anchor = ex.get("anchor_story", "")
        similar = ex.get("similar_story", "")
        if not anchor or not similar:
            continue
        for _ in range(weight):
            examples.append(InputExample(texts=[anchor, similar]))
    logger.info(f"[syn] Built {len(examples)} synthetic contrastive pairs (weight={weight})")
    return examples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--base_model",
        type=str,
        default="/home/maryam_najafi/narrative_similarity2026/assets/nodev_new_stage1_e5",
        help="Path to Stage‑1 fine‑tuned E5 model.",
    )
    ap.add_argument(
        "--train_multiview",
        type=str,
        default="/home/maryam_najafi/narrative_similarity2026/data/train_track_a_multiview.jsonl",
    )
    ap.add_argument(
        "--synthetic_contrastive",
        type=str,
        default="/home/maryam_najafi/narrative_similarity2026/data/synthetic_data_for_contrastive_learning.jsonl",
    )
    ap.add_argument(
        "--output_dir",
        type=str,
        default="/home/maryam_najafi/narrative_similarity2026/assets/nodev_new_mvne_stage2",
    )
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=10)

    # weights + logging
    ap.add_argument(
        "--multiview_weight",
        type=int,
        default=2,
        help="Replication factor for multi‑view Track‑A examples "
             "(they are few but high‑value).",
    )
    ap.add_argument(
        "--synthetic_weight",
        type=int,
        default=1,
        help="Replication factor for synthetic contrastive pairs.",
    )
    ap.add_argument(
        "--disable_synthetic",
        action="store_true",
        help="If set, do not use synthetic contrastive data in Stage‑2.",
    )
    ap.add_argument(
        "--log_file",
        type=str,
        default="/home/maryam_najafi/narrative_similarity2026/assets/mvne_stage2/log.txt",
    )
    args = ap.parse_args()

    logger = setup_logging(args.log_file)
    logger.info("========== Stage 2 Multi‑View (text‑fusion) Training ==========")
    logger.info(f"Base model         : {args.base_model}")
    logger.info(f"Train multiview    : {args.train_multiview}")
    logger.info(f"Synthetic contrast : {args.synthetic_contrastive}")
    logger.info(f"Output dir         : {args.output_dir}")
    logger.info(f"Batch size         : {args.batch_size}")
    logger.info(f"Epochs             : {args.epochs}")
    logger.info(
        f"Weights            : mv={args.multiview_weight}, "
        f"synthetic={args.synthetic_weight}, "
        f"disable_synthetic={args.disable_synthetic}"
    )

    logger.info("[model] Loading Stage‑1 model as base encoder...")
    model = SentenceTransformer(args.base_model)

    # ---- Build training examples ----
    all_examples: List[InputExample] = []

    mv_examples = build_examples_from_multiview(
        args.train_multiview,
        logger,
        weight=args.multiview_weight,
    )
    all_examples.extend(mv_examples)

    if not args.disable_synthetic and args.synthetic_contrastive:
        sc_examples = build_examples_from_synthetic_contrastive(
            args.synthetic_contrastive,
            logger,
            weight=args.synthetic_weight,
        )
        all_examples.extend(sc_examples)
    else:
        logger.info("[syn] Synthetic contrastive data DISABLED for Stage‑2.")

    if not all_examples:
        logger.error("No Stage‑2 training examples assembled. Exiting.")
        raise SystemExit(1)

    logger.info(f"[data] TOTAL Stage‑2 training pairs: {len(all_examples)}")

    train_loader = DataLoader(all_examples, shuffle=True, batch_size=args.batch_size)
    train_loss = losses.MultipleNegativesRankingLoss(model=model)
    warmup_steps = int(len(train_loader) * args.epochs * 0.1)
    logger.info(
        f"[train] Num batches per epoch: {len(train_loader)}, "
        f"warmup_steps: {warmup_steps}"
    )

    # We train for all epochs in a single fit() call; if you want per‑epoch
    # logging/eval mirroring Stage‑1, you can easily wrap this in a loop.
    model.fit(
        train_objectives=[(train_loader, train_loss)],
        epochs=args.epochs,
        warmup_steps=warmup_steps,
        show_progress_bar=True,
        output_path=args.output_dir,
    )

    logger.info(f"[train] Saved Stage‑2 multi‑view model to {args.output_dir}")


if __name__ == "__main__":
    main()
