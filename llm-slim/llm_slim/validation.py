"""Quality validation: reference generations, ROUGE-L, perplexity."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from tqdm import tqdm

from .model_utils import format_prompt


def _rouge_l(reference: str, hypothesis: str) -> float:
    """Lazy-import rouge-score; return F1 of ROUGE-L."""
    from rouge_score import rouge_scorer
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    return scorer.score(reference, hypothesis)["rougeL"].fmeasure


def generate(model: nn.Module, tokenizer, prompt: str, max_new_tokens: int = 100) -> str:
    text = format_prompt(tokenizer, prompt)
    device = next(model.parameters()).device
    inputs = tokenizer(text, return_tensors="pt", truncation=True,
                       max_length=getattr(model.config, "max_position_embeddings", 4096) // 2)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
    new_tokens = out[0, inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


def cache_reference_outputs(
    model: nn.Module, tokenizer, prompts: list[str], max_new_tokens: int = 100
) -> list[str]:
    return [generate(model, tokenizer, p, max_new_tokens) for p in tqdm(prompts, desc="Reference gen")]


def compare_against_reference(
    model: nn.Module,
    tokenizer,
    prompts: list[str],
    references: list[str],
    max_new_tokens: int = 100,
    rouge_threshold: float = 0.5,
) -> dict:
    rows = []
    rouges = []
    for prompt, ref in tqdm(list(zip(prompts, references)), desc="Comparing"):
        hyp = generate(model, tokenizer, prompt, max_new_tokens)
        score = _rouge_l(ref, hyp)
        rouges.append(score)
        rows.append({
            "prompt": prompt,
            "reference": ref,
            "hypothesis": hyp,
            "rouge_l": score,
            "warning": score < rouge_threshold,
        })
    mean = sum(rouges) / len(rouges) if rouges else 0.0
    warnings = [r for r in rows if r["warning"]]
    return {
        "mean_rouge_l": mean,
        "min_rouge_l": min(rouges) if rouges else 0.0,
        "n_warnings": len(warnings),
        "rouge_threshold": rouge_threshold,
        "rows": rows,
    }


def perplexity(model: nn.Module, tokenizer, prompts: list[str]) -> float:
    """Average per-token cross-entropy on the prompt set."""
    device = next(model.parameters()).device
    total_loss = 0.0
    total_tokens = 0
    for prompt in tqdm(prompts, desc="Perplexity"):
        text = format_prompt(tokenizer, prompt)
        enc = tokenizer(text, return_tensors="pt", truncation=True,
                        max_length=getattr(model.config, "max_position_embeddings", 4096) // 2)
        ids = enc["input_ids"].to(device)
        if ids.shape[1] < 2:
            continue
        with torch.no_grad():
            out = model(input_ids=ids, labels=ids)
        # transformers loss is mean over (T-1) tokens.
        n = ids.shape[1] - 1
        total_loss += out.loss.item() * n
        total_tokens += n
    if total_tokens == 0:
        return float("nan")
    return math.exp(total_loss / total_tokens)
