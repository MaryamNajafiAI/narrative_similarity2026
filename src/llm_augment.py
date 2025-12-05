#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
llm_augment.py

Utility functions to load a local HF LLM and call it to annotate stories.
Designed for meta-llama/Meta-Llama-3.1-8B-Instruct or similar instruct models.
"""

from typing import Tuple

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


def load_llm(model_name: str, device: str | None = None) -> Tuple[AutoTokenizer, AutoModelForCausalLM]:
    """
    Load an HF causal LM + tokenizer.

    If `device` is None, we rely on device_map='auto' (good for multi-GPU A100).
    If `device` is a string (e.g. 'cuda:0'), we move the whole model there.
    """
    print(f"[llm_augment] Loading model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # Ensure pad token is defined for generation
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if device is None:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=torch.float16,
            device_map="auto",
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=torch.float16,
        ).to(device)

    model.eval()
    return tokenizer, model


def call_llm(
    tokenizer,
    model,
    prompt: str,
    max_new_tokens: int = 192,
) -> str:
    """
    Run a deterministic generation for a single prompt and return the generated text.
    We do NOT sample here (no temperature / top_p); this is for analysis, not creativity.
    """
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=4096,
    )
    input_ids = inputs["input_ids"].to(model.device)
    attention_mask = inputs["attention_mask"].to(model.device)

    with torch.no_grad():
        output_ids = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,  # deterministic
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )

    # Only decode the newly generated tokens
    gen_ids = output_ids[0, input_ids.shape[1]:]
    text = tokenizer.decode(gen_ids, skip_special_tokens=True)
    return text.strip()
