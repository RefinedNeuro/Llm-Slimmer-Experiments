"""Architecture-aware model loading, layer-list discovery, and saving."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING


DTYPE_MAP = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}


def resolve_dtype(name: str) -> torch.dtype:
    return DTYPE_MAP[name]


def load_model_and_tokenizer(
    model_path: str,
    dtype: torch.dtype = torch.float16,
    device: str = "auto",
    trust_remote_code: bool = True,
    load_in_4bit: bool = False,
):
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=trust_remote_code)

    # Some Qwen multimodal configs nest text-model attrs under config.text_config.
    # The text-only ForCausalLM expects them on the top-level config.
    config = AutoConfig.from_pretrained(model_path, trust_remote_code=trust_remote_code)
    if hasattr(config, "text_config"):
        for k, v in vars(config.text_config).items():
            if not hasattr(config, k):
                setattr(config, k, v)

    kwargs: dict = {"trust_remote_code": trust_remote_code, "torch_dtype": dtype}

    if load_in_4bit:
        # bnb-4bit (NF4) — required for 27B-class models on a single 24 GB card.
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
        # bnb requires device_map; CPU placement isn't supported for 4bit.
        kwargs["device_map"] = "auto" if device == "auto" else {"": device}
        kwargs.pop("torch_dtype", None)  # quant_config drives dtype
    else:
        if device == "auto":
            kwargs["device_map"] = "auto"
        elif device != "cpu":
            kwargs["device_map"] = {"": device}

    model = AutoModelForCausalLM.from_pretrained(model_path, config=config, **kwargs)
    if device == "cpu" and not load_in_4bit:
        model = model.to("cpu")
    model.eval()
    return model, tokenizer


def get_decoder_layers(model: nn.Module) -> nn.ModuleList:
    """Return the ModuleList of transformer decoder blocks for any standard
    decoder-only architecture (Qwen, Llama, Mistral, etc.).
    """
    # Walk known shapes:
    #   model.model.layers           — Llama/Qwen2/Qwen3/Mistral
    #   model.model.language_model.layers — some multimodal Qwen
    #   model.transformer.h          — GPT2/Falcon
    candidates = [
        ("model", "layers"),
        ("model", "language_model", "layers"),
        ("transformer", "h"),
        ("gpt_neox", "layers"),
    ]
    for path in candidates:
        cur = model
        ok = True
        for attr in path:
            if not hasattr(cur, attr):
                ok = False
                break
            cur = getattr(cur, attr)
        if ok and isinstance(cur, nn.ModuleList):
            return cur
    raise RuntimeError(
        f"Could not locate decoder layer list on {type(model).__name__}. "
        "Add a new path to model_utils.get_decoder_layers."
    )


def set_decoder_layers(model: nn.Module, new_layers: nn.ModuleList) -> None:
    """Inverse of get_decoder_layers — replaces the in-place ModuleList."""
    for path in [
        ("model", "layers"),
        ("model", "language_model", "layers"),
        ("transformer", "h"),
        ("gpt_neox", "layers"),
    ]:
        cur = model
        ok = True
        for attr in path[:-1]:
            if not hasattr(cur, attr):
                ok = False
                break
            cur = getattr(cur, attr)
        if ok and hasattr(cur, path[-1]) and isinstance(getattr(cur, path[-1]), nn.ModuleList):
            setattr(cur, path[-1], new_layers)
            return
    raise RuntimeError("Could not set decoder layer list.")


def get_attention_module(layer: nn.Module) -> nn.Module:
    """Return the attention sub-module of a single decoder block."""
    for attr in ("self_attn", "attention", "attn"):
        if hasattr(layer, attr):
            return getattr(layer, attr)
    raise RuntimeError(f"No attention module on {type(layer).__name__}.")


def get_mlp_module(layer: nn.Module) -> nn.Module:
    for attr in ("mlp", "feed_forward"):
        if hasattr(layer, attr):
            return getattr(layer, attr)
    raise RuntimeError(f"No MLP module on {type(layer).__name__}.")


def num_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def save_model(model: nn.Module, tokenizer, output_dir: str) -> None:
    """Save in standard HuggingFace format. Updates config.num_hidden_layers
    to match the current actual layer count first."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    layers = get_decoder_layers(model)
    actual = len(layers)
    if hasattr(model.config, "num_hidden_layers"):
        model.config.num_hidden_layers = actual
    if hasattr(model.config, "text_config") and hasattr(model.config.text_config, "num_hidden_layers"):
        model.config.text_config.num_hidden_layers = actual

    model.save_pretrained(out, safe_serialization=True)
    tokenizer.save_pretrained(out)


def read_prompts(path: str) -> list[str]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [ln.strip() for ln in lines if ln.strip()]


def format_prompt(tokenizer, prompt: str) -> str:
    """Apply chat template if available, else return raw prompt."""
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
    return prompt
