#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
train_stage2_graph_only.py

Stage-2 "graph-only" narrative similarity model.

Idea:
  - For each story, we use ONLY 3 nodes:
      0: theme
      1: events
      2: outcome
  - Node features come from a frozen Stage-1 text encoder.
  - A tiny learnable graph layer mixes these nodes (message passing).
  - The pooled graph embedding is used for narrative similarity:
        sim(anchor, pos) > sim(anchor, neg)
    trained with a margin ranking loss.

This is intentionally small and interpretable:
  - Graph structure is fixed (a directed triangle Theme -> Events -> Outcome).
  - Adjacency weights are learnable.
"""

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sentence_transformers import SentenceTransformer

from data_utils import read_jsonl


# ------------------------- Logging helpers -----------------------------------

def setup_logging(level: str = "INFO"):
    lvl = getattr(logging, level.upper(), logging.INFO)
    fmt = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    logging.basicConfig(level=lvl, format=fmt)


logger = logging.getLogger("stage2_graph_only")


# ------------------------- Data structures -----------------------------------

@dataclass
class StoryViews:
    theme: str
    events: str
    outcome: str


@dataclass
class TripleExample:
    """One labeled triple for Task A, but in graph-only view space."""
    anchor: StoryViews
    pos: StoryViews
    neg: StoryViews


class TripleGraphDataset(Dataset):
    """
    Dataset over train_track_a_multiview.jsonl that:
      - reads the file,
      - turns each triple into (anchor, pos, neg) in terms of (theme, events, outcome).
    """

    def __init__(self, path: str):
        self.path = Path(path)
        rows = read_jsonl(str(self.path))
        logger.info(f"[TripleGraphDataset] Loaded {len(rows)} rows from {self.path}")
        self.examples: List[TripleExample] = []

        for ex in rows:
            label = bool(ex.get("text_a_is_closer", True))

            anchor = StoryViews(
                theme=ex.get("anchor_text_theme", "") or "",
                events=ex.get("anchor_text_events", "") or "",
                outcome=ex.get("anchor_text_outcome", "") or "",
            )

            story_a = StoryViews(
                theme=ex.get("text_a_theme", "") or "",
                events=ex.get("text_a_events", "") or "",
                outcome=ex.get("text_a_outcome", "") or "",
            )

            story_b = StoryViews(
                theme=ex.get("text_b_theme", "") or "",
                events=ex.get("text_b_events", "") or "",
                outcome=ex.get("text_b_outcome", "") or "",
            )

            pos = story_a if label else story_b
            neg = story_b if label else story_a

            self.examples.append(TripleExample(anchor=anchor, pos=pos, neg=neg))

        logger.info(f"[TripleGraphDataset] Built {len(self.examples)} labeled triples.")

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> TripleExample:
        return self.examples[idx]


# ------------------------- Model definition ----------------------------------

class GraphOnlyStoryEncoder(nn.Module):
    """
    Graph-only story encoder:

      Nodes:
        0: theme
        1: events
        2: outcome

      Node features:
        - embeddings from a frozen Stage-1 SentenceTransformer (text encoder).

      Graph layer:
        - fixed node indices,
        - learnable 3x3 adjacency weight matrix,
        - one round of message passing + non-linearity,
        - mean pooling over nodes,
        - projection to final embedding.

    Output:
      - L2-normalized story embedding (vector in R^d).
    """

    def __init__(
        self,
        base_model_path: str,
        freeze_base: bool = True,
        hidden_dim: int = 768,
    ):
        super().__init__()

        logger.info(f"[GraphOnlyStoryEncoder] Loading Stage-1 encoder from {base_model_path}")
        self.base_encoder = SentenceTransformer(base_model_path)

        base_dim = self.base_encoder.get_sentence_embedding_dimension()
        self.node_dim = base_dim
        self.hidden_dim = hidden_dim

        if freeze_base:
            for p in self.base_encoder.parameters():
                p.requires_grad = False
            logger.info("[GraphOnlyStoryEncoder] Base encoder is FROZEN.")
        else:
            logger.info("[GraphOnlyStoryEncoder] Base encoder is TRAINABLE.")

        # Learnable adjacency (3x3) in logit-space; we softmax row-wise before using.
        self.adj_logits = nn.Parameter(torch.zeros(3, 3))

        # Message passing + projection
        self.msg_layer = nn.Linear(base_dim, hidden_dim)
        self.out_layer = nn.Linear(hidden_dim, base_dim)

    def _encode_node_batch(
        self,
        themes: List[str],
        events: List[str],
        outcomes: List[str],
        device: torch.device,
    ) -> torch.Tensor:
        """
        Encode nodes for a batch of stories.

        Returns:
          node_feats: (B, 3, D)
        """
        # All texts in one list for efficiency
        all_texts: List[str] = []
        all_texts.extend(themes)
        all_texts.extend(events)
        all_texts.extend(outcomes)

        # We do not need gradients for base encoder (usually frozen)
        with torch.no_grad():
            node_embs = self.base_encoder.encode(
                all_texts,
                convert_to_tensor=True,
                device=device,
            )  # (3B, D)

        B = len(themes)
        D = node_embs.size(-1)
        node_embs = node_embs.view(3, B, D).permute(1, 0, 2)  # (B, 3, D)
        return node_embs

    def encode_stories(
        self,
        stories: List[StoryViews],
        device: torch.device,
    ) -> torch.Tensor:
        """
        Encode a batch of stories into graph-based embeddings.

        Inputs:
          stories: list of StoryViews of length B.

        Returns:
          emb: (B, D) final L2-normalized embeddings.
        """
        themes = [s.theme or s.events or s.outcome for s in stories]
        events = [s.events or s.theme or s.outcome for s in stories]
        outcomes = [s.outcome or s.events or s.theme for s in stories]

        node_feats = self._encode_node_batch(themes, events, outcomes, device=device)
        # node_feats: (B, 3, D)

        B, N, D = node_feats.shape  # N=3

        # Row-wise softmax over adjacency to get normalized weights
        A_logits = self.adj_logits  # (3,3)
        A = torch.softmax(A_logits, dim=-1)  # (3,3)

        # Broadcast A over batch:
        # node_feats_agg[b] = A @ node_feats[b]
        A_expanded = A.unsqueeze(0)  # (1,3,3)
        node_feats_agg = torch.matmul(A_expanded, node_feats)  # (B,3,D)

        # Message passing + non-linearity
        h = self.msg_layer(node_feats_agg)  # (B,3,H)
        h = F.relu(h)

        # Pool over nodes (mean)
        h_pool = h.mean(dim=1)  # (B,H)

        # Project back to base_dim
        z = self.out_layer(h_pool)  # (B,D)
        z = F.normalize(z, p=2, dim=-1)
        return z


# ------------------------- Training / Evaluation -----------------------------

def collate_triples(batch: List[TripleExample]) -> Tuple[List[StoryViews], List[StoryViews], List[StoryViews]]:
    anchors = [ex.anchor for ex in batch]
    poss = [ex.pos for ex in batch]
    negs = [ex.neg for ex in batch]
    return anchors, poss, negs


def evaluate_model(
    model: GraphOnlyStoryEncoder,
    dataset: TripleGraphDataset,
    batch_size: int,
    device: torch.device,
) -> float:
    """
    Compute Task A accuracy on a dataset:
      - sim(anchor, pos) > sim(anchor, neg)
    """
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_triples)
    correct = 0
    total = 0

    with torch.no_grad():
        for anchors, poss, negs in loader:
            z_anchor = model.encode_stories(anchors, device=device)  # (B,D)
            z_pos = model.encode_stories(poss, device=device)
            z_neg = model.encode_stories(negs, device=device)

            sim_pos = (z_anchor * z_pos).sum(dim=-1)
            sim_neg = (z_anchor * z_neg).sum(dim=-1)

            preds = sim_pos > sim_neg
            correct += preds.long().sum().item()
            total += preds.numel()

    acc = correct / max(total, 1)
    return acc


def train(
    base_model_path: str,
    train_path: str,
    dev_path: str,
    output_dir: str,
    batch_size: int = 16,
    epochs: int = 3,
    lr: float = 1e-3,
    hidden_dim: int = 768,
    log_interval: int = 50,
    eval_interval: int = 200,
    device: str = "cuda",
):
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    logger.info(f"[train] Using device: {device}")

    train_ds = TripleGraphDataset(train_path)
    dev_ds = TripleGraphDataset(dev_path) if dev_path else train_ds

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_triples,
    )

    model = GraphOnlyStoryEncoder(
        base_model_path=base_model_path,
        freeze_base=True,
        hidden_dim=hidden_dim,
    ).to(device)

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr,
    )

    global_step = 0

    for epoch in range(1, epochs + 1):
        model.train()
        logger.info(f"[train] Epoch {epoch}/{epochs} started")
        for anchors, poss, negs in train_loader:
            global_step += 1

            z_anchor = model.encode_stories(anchors, device=device)
            z_pos = model.encode_stories(poss, device=device)
            z_neg = model.encode_stories(negs, device=device)

            sim_pos = (z_anchor * z_pos).sum(dim=-1)
            sim_neg = (z_anchor * z_neg).sum(dim=-1)

            target = torch.ones_like(sim_pos, device=device)
            loss = F.margin_ranking_loss(
                sim_pos,
                sim_neg,
                target=target,
                margin=0.1,
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if global_step % log_interval == 0:
                logger.info(
                    f"[train] Epoch {epoch} Step {global_step} | "
                    f"loss={loss.item():.4f} | "
                    f"adj_logits={model.adj_logits.data.cpu().tolist()}"
                )

            if global_step % eval_interval == 0:
                acc = evaluate_model(model, dev_ds, batch_size=batch_size, device=device)
                logger.info(
                    f"[eval] After step {global_step} | dev_acc={acc:.4f}"
                )

        # End-of-epoch evaluation
        acc = evaluate_model(model, dev_ds, batch_size=batch_size, device=device)
        logger.info(f"[eval] End of epoch {epoch} | dev_acc={acc:.4f}")

    # Save model (just the graph encoder part + base_model_path in config)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "graph_only_encoder.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "base_model_path": base_model_path,
            "hidden_dim": hidden_dim,
        },
        model_path,
    )
    logger.info(f"[train] Saved graph-only encoder to {model_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_model_path", type=str, default="assets/stage1_e5")
    ap.add_argument("--train_path", type=str, default="data/train_track_a_multiview.jsonl")
    ap.add_argument("--dev_path", type=str, default="")
    ap.add_argument("--output_dir", type=str, default="assets/stage2_graph_only")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden_dim", type=int, default=768)
    ap.add_argument("--log_interval", type=int, default=50)
    ap.add_argument("--eval_interval", type=int, default=200)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--log_level", type=str, default="INFO")
    args = ap.parse_args()

    setup_logging(args.log_level)

    train(
        base_model_path=args.base_model_path,
        train_path=args.train_path,
        dev_path=args.dev_path,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        hidden_dim=args.hidden_dim,
        log_interval=args.log_interval,
        eval_interval=args.eval_interval,
        device=args.device,
    )


if __name__ == "__main__":
    main()
