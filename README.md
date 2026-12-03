# Narrative story similarity with multi-view embeddings

[![SemEval-2026 Task 4](https://img.shields.io/badge/SemEval--2026-Task%204-176B70?style=flat-square)](#the-task)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-176B70?style=flat-square)](requirements.txt)
[![License: MIT](https://img.shields.io/badge/license-MIT-555?style=flat-square)](LICENSE)

A system for SemEval-2026 Task 4, Narrative Story Similarity. Two stories can share a plot while
sharing almost no words, and share many words while telling different stories. Here an LLM first
writes down what each story is about (its theme, its chain of events and its outcome), and a sentence
embedding model is then trained to place stories with similar narratives close together.

## The task

| Track | Input | Output |
|---|---|---|
| A | an anchor story and two candidates | which candidate is narratively closer to the anchor |
| B | one story | an embedding whose cosine similarity reflects narrative similarity |

Both tracks use the same bi-encoder. Track A compares `cos(anchor, a)` with `cos(anchor, b)`;
Track B submits the embeddings.

## Method

```mermaid
flowchart LR
    T[Story text] --> V[Llama-3.1-8B-Instruct<br/>theme · events · outcome]
    T --> F
    V --> F[Fused input<br/>THEME / EVENTS / OUTCOME / STORY]
    S1[Stage 1<br/>text-only contrastive] --> S2[Stage 2<br/>multi-view contrastive]
    F --> S2
    S2 --> E[(Story embeddings)]
```

1. **Stage 1, text-only contrastive training.** A SentenceTransformer bi-encoder
   (`BAAI/bge-large-en-v1.5` by default; GTE-large and E5-large were also tried) is fine-tuned with
   `MultipleNegativesRankingLoss` (in-batch negatives) on pairs of an anchor and the story closer to
   it. The pairs come from LLM-generated synthetic data and the task's sample and dev sets.
2. **Narrative views.** `Meta-Llama-3.1-8B-Instruct` reads each story (up to 512 tokens) and returns
   JSON with a 1–2 sentence theme, 3–7 key events in order, and a 1–2 sentence outcome. Decoding is
   greedy, so the views are reproducible.
3. **Stage 2, multi-view training.** Training continues from stage 1 on fused inputs: a retrieval
   instruction followed by the theme, events, outcome and story. Each triple gives the pair
   (anchor, closer story) and pairs that tie each story's fused form to its plain text, so the space
   stays consistent when views are missing.
4. **Inference.** Track A predicts `text_a_is_closer = cos(anchor, a) > cos(anchor, b)`. Track B
   writes an `N × D` array, one row per input story.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu121   # match your CUDA
pip install -r requirements.txt
huggingface-cli login        # Llama 3.1 is a gated model
```

One A100-class GPU runs every step. The task data comes from the organisers and is not part of
this repository. The scripts expect this layout:

```text
data/
├── sample_data/sample_track_a.jsonl
├── dev_data/dev_track_a.jsonl
├── dev_data/dev_track_b.jsonl
├── synthetic_data_for_contrastive_learning.jsonl   # {"anchor_story", "similar_story"}
├── synthetic_data_for_classification.jsonl         # Track A format
├── test_track_a.jsonl
└── test_track_b.jsonl
```

Track A lines hold `anchor_text`, `text_a`, `text_b` and, except in the test set, `text_a_is_closer`.
Track B lines hold `text`.

## Running the pipeline

Run from the repository root and pass paths explicitly: the defaults in the scripts point to the
original training server.

```bash
# 1. Stage 1: text-only contrastive training
python src/train_stage1_text.py \
  --base_model BAAI/bge-large-en-v1.5 \
  --synthetic_contrastive data/synthetic_data_for_contrastive_learning.jsonl \
  --synthetic_classification data/synthetic_data_for_classification.jsonl \
  --dev_track_a data/dev_data/dev_track_a.jsonl \
  --sample_track_a data/sample_data/sample_track_a.jsonl \
  --output_dir assets/stage1 --log_file assets/stage1.log

# 2. Narrative views written by the LLM
python src/make_narrative_views_a.py \
  --priority_paths data/sample_data/sample_track_a.jsonl data/dev_data/dev_track_a.jsonl \
  --extra_paths data/synthetic_data_for_classification.jsonl \
  --output_path data/train_track_a_multiview.jsonl

# 3. Stage 2: multi-view training, starting from stage 1
python src/train_multiview_embed.py \
  --base_model assets/stage1 \
  --train_multiview data/train_track_a_multiview.jsonl \
  --synthetic_contrastive data/synthetic_data_for_contrastive_learning.jsonl \
  --output_dir assets/stage2

# 4. Test-set submissions
mkdir -p output/test
python src/make_submission_test_a.py --model_path assets/stage2 \
  --test_track_a data/test_track_a.jsonl --output_path output/test/track_a.jsonl
python src/make_submission_test_b.py --model_path assets/stage2 \
  --test_track_b data/test_track_b.jsonl \
  --output_npy output/test/track_b.npy --output_jsonl output/test/track_b.jsonl
```

Zip the Track A JSONL and the Track B `.npy` and upload them to the task's CodaBench page.

## Repository layout

| File | Purpose |
|---|---|
| `src/train_stage1_text.py` | Stage 1 contrastive training |
| `src/make_narrative_views_a.py`, `src/llm_augment.py` | Theme, events and outcome views from the LLM |
| `src/narrative_multiview_model.py` | Builds the fused multi-view input |
| `src/train_multiview_embed.py` | Stage 2 multi-view training |
| `src/make_submission_task_a.py`, `src/make_submission_task_b.py` | Dev-set predictions |
| `src/make_submission_test_a.py`, `src/make_submission_test_b.py` | Test-set submissions |
| `src/data_utils.py` | JSONL helpers |
| `src/ext_tell_me_again.py` | Extra pairs from the Tell Me Again! dataset (not used by default) |

## Notes

- Test submissions encode the raw story text; views are generated for training data only.
- Training uses sentence-transformers defaults for the optimiser and learning rate. Stage 1 uses a
  batch of 32 and stage 2 a batch of 16 for 10 epochs, both with 10% warm-up.

## License

MIT. Built by [Maryam Najafi](https://maryamnajafiai.github.io).
