"""Shared profiling infrastructure: hook installation and prompt forward-pass runner."""

from __future__ import annotations

import contextlib
import gc
from typing import Callable, Iterable

import torch
import torch.nn as nn
from tqdm import tqdm

from .model_utils import format_prompt


@contextlib.contextmanager
def hooks(modules: Iterable[nn.Module], pre_fn: Callable | None = None, post_fn: Callable | None = None):
    """Register forward pre/post hooks on each module; cleanly remove on exit."""
    handles = []
    try:
        for m in modules:
            if pre_fn is not None:
                handles.append(m.register_forward_pre_hook(pre_fn))
            if post_fn is not None:
                handles.append(m.register_forward_hook(post_fn))
        yield
    finally:
        for h in handles:
            h.remove()


def run_forward_pass(
    model: nn.Module,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 200,
    do_generate: bool = True,
) -> torch.Tensor:
    """Run a single prompt through the model; returns generated token ids.

    If do_generate=False, runs a single forward pass on the prompt only (faster
    and sufficient for hidden-state profiling).
    """
    text = format_prompt(tokenizer, prompt)
    device = next(model.parameters()).device
    inputs = tokenizer(text, return_tensors="pt", truncation=True,
                       max_length=getattr(model.config, "max_position_embeddings", 4096) // 2)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        if do_generate:
            return model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )
        else:
            model(**inputs)
            return inputs["input_ids"]


def profile_prompts(
    model: nn.Module,
    tokenizer,
    prompts: list[str],
    profile_fn: Callable[[nn.Module, dict], None],
    state: dict,
    do_generate: bool = False,
    max_new_tokens: int = 64,
    desc: str = "Profiling",
) -> None:
    """For each prompt: install hooks via profile_fn(model, state), run forward.

    The hooks themselves are managed by profile_fn — this just iterates prompts
    and accumulates state across them.
    """
    for prompt in tqdm(prompts, desc=desc):
        state["_current_prompt"] = prompt
        profile_fn(model, state)  # installs hooks for this prompt + records
        run_forward_pass(model, tokenizer, prompt,
                         max_new_tokens=max_new_tokens,
                         do_generate=do_generate)
        # caller's profile_fn is responsible for hook removal between prompts
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
