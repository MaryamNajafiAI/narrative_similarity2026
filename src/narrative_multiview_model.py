from typing import List
import numpy as np
from sentence_transformers import SentenceTransformer

BASE_PROMPT = "Retrieve stories with a similar narrative to the given story. "


def build_model(model_name: str) -> SentenceTransformer:
    model = SentenceTransformer(model_name)
    try:
        if getattr(model, "max_seq_length", None) is not None:
            model.max_seq_length = max(4096, model.max_seq_length)
    except Exception:
        pass
    return model


def fuse_views(text: str, theme: str, events: str, outcome: str) -> str:
    parts = []
    if theme:
        parts.append("THEME: " + theme)
    if events:
        parts.append("EVENTS: " + events)
    if outcome:
        parts.append("OUTCOME: " + outcome)
    if text:
        parts.append("STORY: " + text)
    fused = "\n".join(parts)
    return BASE_PROMPT + fused


def embed_fused(model: SentenceTransformer, fused_texts: List[str]) -> np.ndarray:
    emb = model.encode(
        fused_texts,
        batch_size=8,
        convert_to_numpy=True,
        show_progress_bar=False,
        normalize_embeddings=True,
    )
    return emb
