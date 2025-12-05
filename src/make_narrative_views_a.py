#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
make_narrative_views_a.py

Create multi-view narrative annotations (theme, events, outcome) for Track A data:

Inputs (JSONL with triples):
  - sample_data/sample_track_a.jsonl
  - dev_data/dev_track_a.jsonl
  - synthetic_data_for_classification.jsonl

Output (JSONL with triples + views):
  - train_track_a_multiview.jsonl

For each *story* (anchor_text, text_a, text_b) we ask a large LLM to produce:
  {
    "theme":  "short abstract description",
    "events": ["event 1", "event 2", ...],
    "outcome": "how the story ends"
  }

We:
  - ALWAYS annotate all sample + dev stories ("priority"),
  - Optionally annotate a random subset of synthetic stories ("extra"),
  - Attach the resulting views back to all triples.
"""

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import torch
from tqdm import tqdm

from data_utils import read_jsonl
from llm_augment import load_llm  # must return (tokenizer, model)


# --------------------------- Parsing helpers ---------------------------------


def _normalize_field(value: Any) -> str:
    """Convert theme/events/outcome value to a clean string."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        parts = [str(v).strip() for v in value if v is not None]
        parts = [p for p in parts if p]
        return "\n".join(parts)
    if isinstance(value, dict):
        parts = []
        for k, v in value.items():
            if v is None:
                continue
            parts.append(f"{k}: {str(v).strip()}")
        return "\n".join(parts)
    return str(value).strip()


def _strip_code_fence(text: str) -> str:
    """Remove ```json ... ``` or ``` fences if present."""
    text = text.strip()
    # Leading fence
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", text, count=1)
    # Trailing fence
    text = re.sub(r"\s*```$", "", text, count=1)
    return text.strip()


def _extract_first_json_object(text: str) -> str:
    """
    Try to extract the first {...} JSON object substring from text.
    Very simple bracket counter; good enough for our completions.
    """
    start = text.find("{")
    if start == -1:
        return text

    depth = 0
    for i in range(start, len(text)):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    # If we never close, just return from first '{' (might still be invalid)
    return text[start:]


def process_story(raw_completion: str) -> Tuple[str, str, str]:
    """
    Parse the raw LLM completion into (theme, events, outcome).

    Handles:
      - extra prose before/after JSON,
      - ```json code fences,
      - JSON object embedded in longer text,
      - events as list or string,
      - falls back to putting everything into `theme` if parsing fails.
    """
    raw = (raw_completion or "").strip()
    if not raw:
        return "", "", ""

    # Strip obvious fences
    raw = _strip_code_fence(raw)

    # Try to extract a { ... } object if there is other junk
    candidate = _extract_first_json_object(raw)

    parsed: Any = None
    try:
        parsed = json.loads(candidate)
    except Exception:
        # Sometimes model double-encodes JSON as a string
        try:
            parsed_str = json.loads(candidate)
            if isinstance(parsed_str, str) and parsed_str.strip().startswith("{"):
                parsed = json.loads(parsed_str.strip())
        except Exception:
            parsed = None

    if not isinstance(parsed, dict):
        # Give up: treat entire text as a theme-like summary
        theme = _normalize_field(raw)
        return theme, "", ""

    theme = _normalize_field(parsed.get("theme"))
    events = _normalize_field(parsed.get("events"))
    outcome = _normalize_field(parsed.get("outcome"))
    return theme, events, outcome


# ------------------------------ LLM helper -----------------------------------


def call_llm(tokenizer, model, story: str, max_new_tokens: int = 200, max_story_tokens: int = 512) -> str:
    """
    Ask the LLM for a JSON description of (theme, events, outcome) for one story.
    Returns the raw decoded completion string.
    """
    # Truncate story to avoid huge context → truncation of JSON
    story_tokens = tokenizer(
        story,
        truncation=True,
        max_length=max_story_tokens,
        return_tensors="pt",
    )
    truncated_story = tokenizer.decode(
        story_tokens["input_ids"][0], skip_special_tokens=True
    )

    prompt = f"""
You are an expert narrative analyst.

Given the following story, return ONLY a single JSON object with exactly these keys:
  "theme"  (string, 1–2 sentences),
  "events" (list of 3–7 short strings, each describing one main event),
  "outcome" (string, 1–2 sentences).

Do NOT write explanations, headings, or any text before or after the JSON.
Your entire reply MUST be valid JSON, like this:

{{
  "theme": "A woman struggles with independence.",
  "events": [
    "She leaves her husband.",
    "She moves to a new city.",
    "She starts a new job."
  ],
  "outcome": "She finds a new sense of self."
}}

Story:
\"\"\"{truncated_story}\"\"\"
""".strip()

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
    )
    input_ids = inputs["input_ids"].to(model.device)
    attention_mask = inputs["attention_mask"].to(model.device)

    with torch.no_grad():
        output_ids = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            temperature=0.1,
            top_p=0.9,
            do_sample=False,
        )

    # Drop the prompt part of the sequence
    generated_ids = output_ids[0, input_ids.shape[1] :]
    completion = tokenizer.decode(
        generated_ids, skip_special_tokens=True
    ).strip()
    return completion


# --------------------------- data utilities ----------------------------------


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for ex in rows:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")


def collect_stories(rows: List[Dict[str, Any]], keys=("anchor_text", "text_a", "text_b")) -> List[str]:
    seen = set()
    ordered: List[str] = []
    for ex in rows:
        for k in keys:
            s = ex.get(k, "")
            if not s:
                continue
            if s not in seen:
                seen.add(s)
                ordered.append(s)
    return ordered


# ------------------------------ main script ----------------------------------


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--llm_model_name",
        type=str,
        default="meta-llama/Meta-Llama-3.1-8B-Instruct",
        help="HF model name of the instruction-tuned LLM used for annotation.",
    )
    ap.add_argument(
        "--priority_paths",
        nargs="+",
        default=[
            "/home/maryam_najafi/narrative_similarity2026/data/sample_data/sample_track_a.jsonl",
            # "/home/maryam_najafi/narrative_similarity2026/data/dev_data/dev_track_a.jsonl",
        ],
        help="JSONL files with *labeled* triples that we always fully annotate.",
    )
    ap.add_argument(
        "--extra_paths",
        nargs="+",
        default=[
            "/home/maryam_najafi/narrative_similarity2026/data/synthetic_data_for_classification.jsonl",
        ],
        help="Additional Track-A-like files (e.g., synthetic) from which we sample.",
    )
    ap.add_argument(
        "--limit_extra_stories",
        type=int,
        default=900,
        help="Maximum number of *synthetic* stories to annotate. "
             "Set <=0 to annotate all synthetic stories.",
    )
    ap.add_argument(
        "--output_path",
        type=str,
        default="/home/maryam_najafi/narrative_similarity2026/data/train_track_a_multiview_nodev.jsonl",
        help="Where to write the combined triples with *_theme/events/outcome fields.",
    )
    ap.add_argument(
        "--max_new_tokens",
        type=int,
        default=200,
        help="Max new tokens for the JSON completion.",
    )
    ap.add_argument(
        "--max_story_tokens",
        type=int,
        default=512,
        help="Max tokens for story text in the prompt.",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for sampling extra stories.",
    )
    ap.add_argument(
        "--print_every",
        type=int,
        default=2,
        help="If >0, pretty-print every Nth annotated story while running "
        "(use 1 to print all).",
    )
    ap.add_argument(
        "--preview_only_n",
        type=int,
        default=0,
        help="If >0, annotate only the first N stories, print them, "
        "and still build the output on that subset.",
    )
    args = ap.parse_args()

    random.seed(args.seed)

    print(f"[make_narrative_views_a] Loading LLM {args.llm_model_name}")
    tokenizer, model = load_llm(args.llm_model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
        model.config.pad_token_id = tokenizer.eos_token_id
    print(f"[llm_augment] Model device: {model.device}")

    # ---------------- load priority + extra triples -----------------
    priority_rows: List[Dict[str, Any]] = []
    for path in args.priority_paths:
        p = Path(path)
        rows = read_jsonl(str(p))
        priority_rows.extend(rows)
        print(f"[make_narrative_views_a] PRIORITY: loaded {len(rows)} rows from {p}")

    extra_rows: List[Dict[str, Any]] = []
    for path in args.extra_paths:
        p = Path(path)
        rows = read_jsonl(str(p))
        extra_rows.extend(rows)
        print(f"[make_narrative_views_a] EXTRA: loaded {len(rows)} rows from {p}")

    total_triples = len(priority_rows) + len(extra_rows)
    print(f"[make_narrative_views_a] TOTAL triples (priority + extra): {total_triples}")

    # ---------------- collect unique stories ------------------------
    priority_stories = collect_stories(priority_rows)
    print(f"[make_narrative_views_a] Unique PRIORITY stories: {len(priority_stories)}")

    extra_stories_all = collect_stories(extra_rows)
    # Remove any story already in priority
    extra_set = [s for s in extra_stories_all if s not in set(priority_stories)]
    print(f"[make_narrative_views_a] Unique EXTRA stories (synthetic-only): {len(extra_set)}")

    # Sample synthetic stories if requested
    if args.limit_extra_stories > 0 and len(extra_set) > args.limit_extra_stories:
        extra_stories = random.sample(extra_set, args.limit_extra_stories)
        print(
            f"[make_narrative_views_a] limit_extra_stories={args.limit_extra_stories}: "
            f"randomly sampled {len(extra_stories)} extra stories out of {len(extra_set)}"
        )
    else:
        extra_stories = extra_set
        print(
            f"[make_narrative_views_a] Using all {len(extra_stories)} extra stories "
            f"(limit_extra_stories={args.limit_extra_stories})"
        )

    stories_to_annotate = priority_stories + extra_stories
    if args.preview_only_n > 0:
        stories_to_annotate = stories_to_annotate[: args.preview_only_n]
        print(
            f"[make_narrative_views_a] PREVIEW MODE: only annotating first "
            f"{len(stories_to_annotate)} stories"
        )

    print(
        f"[make_narrative_views_a] TOTAL stories to annotate with LLM: "
        f"{len(stories_to_annotate)}"
    )

    # ---------------- annotate stories with LLM ----------------------
    cache: Dict[str, Tuple[str, str, str]] = {}

    for idx, story in enumerate(
        tqdm(stories_to_annotate, desc="Annotating stories", unit="story"), start=1
    ):
        try:
            raw = call_llm(
                tokenizer,
                model,
                story,
                max_new_tokens=args.max_new_tokens,
                max_story_tokens=args.max_story_tokens,
            )
            theme, events, outcome = process_story(raw)
        except Exception as e:
            print(f"[WARN] Failed to annotate story (len={len(story)}): {e}")
            theme, events, outcome = "", "", ""
        cache[story] = (theme, events, outcome)
        # -------- pretty-print intermediate results --------
        if args.print_every > 0 and idx % args.print_every == 0:
            print("\n" + "=" * 80)
            print(f"[DEBUG] Story {idx}/{len(stories_to_annotate)}")
            short_story = story.replace("\n", " ")
            if len(short_story) > 400:
                short_story = short_story[:400] + "..."
            print(f"STORY  : {short_story}")
            print(f"THEME  : {theme if theme else '[EMPTY]'}")
            print(f"EVENTS : {events if events else '[EMPTY]'}")
            print(f"OUTCOME: {outcome if outcome else '[EMPTY]'}")
            print("=" * 80 + "\n")

    # ---------------- attach views back to triples -------------------
    def attach_views(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for ex in rows:
            new_ex = dict(ex)
            for key in ("anchor_text", "text_a", "text_b"):
                story = ex.get(key, "")
                theme, events, outcome = cache.get(story, ("", "", ""))
                new_ex[f"{key}_theme"] = theme
                new_ex[f"{key}_events"] = events
                new_ex[f"{key}_outcome"] = outcome
            out.append(new_ex)
        return out

    priority_with_views = attach_views(priority_rows)
    extra_with_views = attach_views(extra_rows)

    all_rows_with_views = priority_with_views + extra_with_views

    out_path = Path(args.output_path)
    write_jsonl(out_path, all_rows_with_views)
    print(
        f"[make_narrative_views_a] Wrote {len(all_rows_with_views)} triples with views to {out_path}"
    )


if __name__ == "__main__":
    main()
