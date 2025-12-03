# Narrative Similarity – Advanced Multi‑View Narrative Embeddings

This repo is an **innovative research system** for SemEval‑2026 Task 4
(Narrative Story Similarity), designed for **A100‑class GPUs** and powerful
LLMs.

Instead of just training a classifier, we learn a **multi‑view narrative
representation** that combines:

1. **Raw story text**
2. **LLM‑generated views**
   - abstract **theme**
   - ordered **event chain**
   - final **outcome / resolution**
3. **Metric‑learning over triples**: anchor–positive > anchor–negative
4. **View‑invariant contrastive learning**: all views of the *same* story
   must map close together.

The architecture is inspired by recent work on:

- StoryEmb – Narrative‑Focused Story Embeddings (Hatzel & Biemann, EMNLP 2024)
- LLM2Vec / E5‑Mistral – LLMs as powerful text embedders
- Narrative graphs & event‑based plot models (NarGNN, NGEP, Narrative Graph)

We implement a practical, fully runnable system that you can train on a single
A100 and submit to CodaBench.

## Tracks

- **Track A**: Decide if `text_a` is narratively closer to the anchor than
  `text_b`.  
  → We compare **cosine similarity** in the learned narrative space.

- **Track B**: Produce an embedding for each story (`text`) such that cosine
  similarity reflects narrative similarity.

Both tracks share **one multi‑view embedding model**.

---

## 1. Install

```bash
python -m venv .venv
source .venv/bin/activate         # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The requirements assume CUDA + an A100‑sized GPU.

---

## 2. Data layout

Put the official JSONL files like this:

```text
narrative_similarity_advanced/
  README.md
  requirements.txt
  src/
  data/
    train_track_a.jsonl
    train_track_b.jsonl      # optional
    test/
      track_a.jsonl
      track_b.jsonl
```

`train_track_a.jsonl` format:

```json
{
  "anchor_text": "...",
  "text_a": "...",
  "text_b": "...",
  "text_a_is_closer": true
}
```

---

## 3. Step 1 – Generate multi‑view narrative annotations with an LLM

Use any strong open LLM that fits on your A100, e.g.:

- meta-llama/Meta-Llama-3.1-8B-Instruct
- mistralai/Mistral-7B-Instruct-v0.3
- Qwen/Qwen2.5-7B-Instruct

This step **stays within task constraints**: each view is produced from the
story alone (no cross‑story info).

```bash
python -m src.make_narrative_views \
  --model_name meta-llama/Meta-Llama-3.1-8B-Instruct \
  --track_a_in data/train_track_a.jsonl \
  --track_a_out data/train_track_a_multiview.jsonl \
  --max_new_tokens 256
```

For each story (anchor, A, B) we create:

- `*_theme` – 1–2 sentences about abstract theme & conflict
- `*_events` – numbered list of 6–10 key events in order
- `*_outcome` – 1–2 sentences summarizing the resolution

Example fields:

```json
{
  "anchor_text": "...",
  "anchor_theme": "The story explores loyalty versus duty in wartime.",
  "anchor_events": "1. Irish rebel meets English aristocrat ...",
  "anchor_outcome": "Riordan survives and the couple faces an uncertain future.",
  "text_a": "...",
  "text_a_theme": "...",
  "text_a_events": "...",
  "text_a_outcome": "..."
}
```

You can re‑run this script with different LLMs or prompts for ablations.

---

## 4. Step 2 – Train the Multi‑View Narrative Embedding (MV‑NE) model

Base model defaults to a strong LLM‑based embedder like `intfloat/e5-mistral-7b-instruct`
(you can switch to any SentenceTransformers‑compatible model).

```bash
python -m src.train_multiview_embed \
  --base_model intfloat/e5-mistral-7b-instruct \
  --train_multiview data/train_track_a_multiview.jsonl \
  --output_dir assets/mvne-e5-mistral \
  --batch_size 8 \
  --epochs 3
```

Training signals:

1. **Narrative alignment (across stories)**  
   For each triple, we treat fused anchor and fused closer story as positives
   in a MultipleNegativesRankingLoss batch.
2. **View invariance (within a story)**  
   For the same story, we pair fused view with a text‑only view, forcing the
   encoder to ignore superficial formatting differences and focus on underlying
   narrative content.

---

## 5. Inference – Track A

```bash
python -m src.infer_track_a \
  --model_dir assets/mvne-e5-mistral \
  --input_path data/test/track_a.jsonl \
  --output_path track_a.jsonl \
  --use_multiview
```

We embed:

- anchor fused view = THEME + EVENTS + OUTCOME + STORY
- candidate fused views likewise

and compare cosine similarity (`text_a_is_closer = sim(anchor,A) >= sim(anchor,B)`).

---

## 6. Inference – Track B

```bash
python -m src.infer_track_b \
  --model_dir assets/mvne-e5-mistral \
  --input_path data/test/track_b.jsonl \
  --output_path track_b.jsonl \
  --llm_model_name meta-llama/Meta-Llama-3.1-8B-Instruct
```

We use the same LLM to generate theme/events/outcome for each test story,
fuse views, and embed them.

The output JSONL has:

```json
{
  "text": "...",
  "embeddings": [0.0123, -0.0456, ...]
}
```

Dimensionality is determined by the base model.

---

## 7. CodaBench submission

```bash
python -m src.make_submissions \
  --model_dir assets/mvne-e5-mistral \
  --test_track_a data/test/track_a.jsonl \
  --test_track_b data/test/track_b.jsonl \
  --output_zip submission.zip \
  --llm_model_name meta-llama/Meta-Llama-3.1-8B-Instruct
```

This writes `submission.zip` with:

- `track_a.jsonl`
- `track_b.jsonl`

---

## 8. Where is the creativity?

1. **Multi‑view narrative decomposition** using an LLM into theme, events,
   and outcome — exactly the three similarity dimensions in the task definition.
2. **View‑invariant contrastive learning**: all views of a story are pulled
   together, while anchor+closer are pulled closer than anchor+farther.
3. **Powerful LLMs used structurally** as *narrative analyzers*, not just
   encoders.
4. A single embedding model solves both tracks under the strict Track B
   constraint (story‑local embeddings).
