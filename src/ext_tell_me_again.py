"""Optional integration with the Tell-Me-Again dataset.

Install via:
    pip install tell_me_again

Then you can do:

    from src.ext_tell_me_again import build_tell_me_again_examples
    examples = build_tell_me_again_examples(split="train")

and feed `examples` into a SentenceTransformers training loop as additional
contrastive pairs.
"""

from typing import List
from sentence_transformers import InputExample

try:
    from tell_me_again import SimilarityDataset
except Exception:  # pragma: no cover - optional dependency
    SimilarityDataset = None


def build_tell_me_again_examples(split: str = "train") -> List[InputExample]:
    if SimilarityDataset is None:
        raise ImportError("tell_me_again is not installed. Run `pip install tell_me_again`.")

    ds = SimilarityDataset()
    pairs = ds[split]
    examples: List[InputExample] = []
    for pair in pairs:
        label = pair.get("label", 0)
        if label != 1:
            continue
        text_a = pair["text_a"]
        text_b = pair["text_b"]
        examples.append(InputExample(texts=[text_a, text_b]))
    return examples
