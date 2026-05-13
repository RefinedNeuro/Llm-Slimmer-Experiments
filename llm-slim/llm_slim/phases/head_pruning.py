"""Phase 2 — Attention head pruning.

For each attention layer we compute, per query head, the mean(|head_output|)
across all prompts. We rank heads globally and zero (or physically slice) the
bottom fraction. For Grouped Query Attention (GQA), all Q-heads sharing a KV
group are treated as one pruning unit so we never split a group.
"""

from __future__ import annotations

import gc
from dataclasses import dataclass

import torch
import torch.nn as nn
from tqdm import tqdm

from ..model_utils import (
    get_decoder_layers,
    get_attention_module,
    format_prompt,
)
from ..bnb_helpers import (
    is_4bit_linear,
    dequantize_weight,
    get_bias,
    replace_with_bf16_linear,
)


@dataclass
class HeadScore:
    layer: int
    kv_group: int          # KV-head index (== query head index when no GQA)
    importance: float
    n_q_heads_in_group: int


def _attention_dims(attn: nn.Module, config) -> tuple[int, int, int]:
    """Return (num_heads, num_kv_heads, head_dim) for this attention module."""
    num_heads = getattr(attn, "num_heads", None) or config.num_attention_heads
    num_kv = (
        getattr(attn, "num_key_value_heads", None)
        or getattr(config, "num_key_value_heads", None)
        or num_heads
    )
    head_dim = (
        getattr(attn, "head_dim", None)
        or getattr(config, "head_dim", None)
        or (config.hidden_size // num_heads)
    )
    return num_heads, num_kv, head_dim


def _is_standard_attention(layer: nn.Module) -> bool:
    """True iff this layer's attention has q_proj/k_proj/v_proj/o_proj.

    Hybrid models like Qwen3.5/3.6 alternate full_attention and linear_attention
    (Mamba/SSM-style) layers — we can only prune heads from the full ones.
    """
    try:
        attn = get_attention_module(layer)
    except RuntimeError:
        return False
    return all(hasattr(attn, n) for n in ("q_proj", "k_proj", "v_proj", "o_proj"))


def score_heads(
    model: nn.Module,
    tokenizer,
    prompts: list[str],
) -> list[HeadScore]:
    """One score per (layer, kv_group). Q-heads in a group are aggregated."""
    layers = get_decoder_layers(model)
    config = model.config

    # importance[layer][kv_group] running sum, plus count for averaging.
    layer_dims = []
    sums: list[list[float]] = []
    counts: list[list[int]] = []
    standard: list[bool] = []
    for layer in layers:
        std = _is_standard_attention(layer)
        standard.append(std)
        if std:
            attn = get_attention_module(layer)
            nh, nkv, hd = _attention_dims(attn, config)
        else:
            nh, nkv, hd = 0, 0, 0
        layer_dims.append((nh, nkv, hd))
        sums.append([0.0] * nkv)
        counts.append([0] * nkv)

    handles = []

    def make_hook(layer_idx):
        nh, nkv, hd = layer_dims[layer_idx]
        q_per_kv = nh // nkv

        def hook(_module, _args, output):
            # output is typically a tuple (attn_output, attn_weights, ...) or a tensor.
            t = output[0] if isinstance(output, tuple) else output
            if not isinstance(t, torch.Tensor) or t.dim() != 3:
                return
            # [B, T, H_total]; reshape to [B, T, nh, hd]
            B, T, total = t.shape
            if total != nh * hd:
                return
            heads = t.detach().view(B, T, nh, hd).abs().float().mean(dim=(0, 1, 3))
            # Aggregate q_per_kv consecutive Q-heads into their KV group.
            grouped = heads.view(nkv, q_per_kv).mean(dim=1)
            for g in range(nkv):
                sums[layer_idx][g] += grouped[g].item()
                counts[layer_idx][g] += 1

        return hook

    for i, layer in enumerate(layers):
        if not standard[i]:
            continue
        attn = get_attention_module(layer)
        handles.append(attn.register_forward_hook(make_hook(i)))

    try:
        device = next(model.parameters()).device
        for prompt in tqdm(prompts, desc="Head importance"):
            text = format_prompt(tokenizer, prompt)
            inputs = tokenizer(
                text, return_tensors="pt", truncation=True,
                max_length=getattr(config, "max_position_embeddings", 4096) // 2,
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.no_grad():
                model(**inputs)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()
    finally:
        for h in handles:
            h.remove()

    out: list[HeadScore] = []
    for layer_idx, (nh, nkv, _) in enumerate(layer_dims):
        if nkv == 0:
            continue
        q_per_kv = nh // nkv
        for g in range(nkv):
            c = counts[layer_idx][g]
            mean_imp = sums[layer_idx][g] / c if c else float("inf")
            out.append(HeadScore(layer_idx, g, mean_imp, q_per_kv))
    return out


def select_heads_to_prune(
    scores: list[HeadScore],
    layer_dims: list[tuple[int, int, int]],
    ratio: float,
    importance_score_ratio: float = 1.0,
) -> dict[int, set[int]]:
    """Returns {layer_idx: {kv_group_indices_to_prune}}.

    Globally ranks all KV-groups by importance ascending. Removes bottom `ratio`
    weighted by Q-heads-per-group, but enforces a 50% per-layer floor on
    surviving KV groups.
    """
    if ratio <= 0:
        return {}
    importance_score_ratio = max(0.0, min(1.0, importance_score_ratio))
    # Only standard attention layers contribute Q heads we can prune.
    total_q = sum(nh for nh, nkv, _ in layer_dims if nkv > 0)
    target_q_remove = int(total_q * ratio)
    if total_q == 0:
        return {}

    ordered = sorted(scores, key=lambda s: s.importance)
    if importance_score_ratio < 1.0 and ordered:
        low = ordered[0].importance
        high = ordered[-1].importance
        if high > low:
            cutoff = low + (high - low) * importance_score_ratio
            ordered = [s for s in ordered if s.importance <= cutoff]
    pruned: dict[int, set[int]] = {}
    removed_q = 0

    for s in ordered:
        if removed_q >= target_q_remove:
            break
        nh, nkv, _ = layer_dims[s.layer]
        # 50% floor — never let a layer drop below half its KV groups.
        already = pruned.get(s.layer, set())
        if len(already) + 1 > nkv // 2:
            continue
        pruned.setdefault(s.layer, set()).add(s.kv_group)
        removed_q += s.n_q_heads_in_group
    return pruned


def _zero_out_qkv_o(
    attn: nn.Module,
    nh: int,
    nkv: int,
    head_dim: int,
    kv_groups_to_prune: set[int],
) -> None:
    """Zero out rows of q/k/v_proj and corresponding columns of o_proj for the
    pruned KV groups. Tensor shapes are unchanged so the model still loads.

    For bnb-4bit ``Linear4bit`` modules, weights are packed int4 + scales —
    we can't slice them in place. We dequantize to BF16, zero the rows/cols,
    and swap the module for a plain ``nn.Linear``. ``nn.Linear`` paths use
    the original in-place pattern.
    """
    q_per_kv = nh // nkv
    proj_names = ("q_proj", "k_proj", "v_proj", "o_proj")
    has_4bit = any(is_4bit_linear(getattr(attn, n, None)) for n in proj_names if hasattr(attn, n))

    if not has_4bit:
        with torch.no_grad():
            for g in kv_groups_to_prune:
                q_start = g * q_per_kv * head_dim
                q_end = q_start + q_per_kv * head_dim
                attn.q_proj.weight.data[q_start:q_end, :] = 0
                if getattr(attn.q_proj, "bias", None) is not None:
                    attn.q_proj.bias.data[q_start:q_end] = 0

                kv_start = g * head_dim
                kv_end = kv_start + head_dim
                attn.k_proj.weight.data[kv_start:kv_end, :] = 0
                attn.v_proj.weight.data[kv_start:kv_end, :] = 0
                if getattr(attn.k_proj, "bias", None) is not None:
                    attn.k_proj.bias.data[kv_start:kv_end] = 0
                if getattr(attn.v_proj, "bias", None) is not None:
                    attn.v_proj.bias.data[kv_start:kv_end] = 0

                attn.o_proj.weight.data[:, q_start:q_end] = 0
        return

    # 4-bit path: dequantize each projection once, zero all selected ranges,
    # then install a BF16 nn.Linear with the modified weight.
    weights = {n: dequantize_weight(getattr(attn, n)) for n in proj_names}
    biases = {n: get_bias(getattr(attn, n)) for n in proj_names}

    for g in kv_groups_to_prune:
        q_start = g * q_per_kv * head_dim
        q_end = q_start + q_per_kv * head_dim
        weights["q_proj"][q_start:q_end, :] = 0
        if biases["q_proj"] is not None:
            biases["q_proj"][q_start:q_end] = 0

        kv_start = g * head_dim
        kv_end = kv_start + head_dim
        weights["k_proj"][kv_start:kv_end, :] = 0
        weights["v_proj"][kv_start:kv_end, :] = 0
        if biases["k_proj"] is not None:
            biases["k_proj"][kv_start:kv_end] = 0
        if biases["v_proj"] is not None:
            biases["v_proj"][kv_start:kv_end] = 0

        weights["o_proj"][:, q_start:q_end] = 0

    for n in proj_names:
        replace_with_bf16_linear(attn, n, weights[n], bias=biases[n])


def apply_head_pruning(
    model: nn.Module,
    pruned: dict[int, set[int]],
    physical: bool = False,
) -> None:
    """Apply pruning to attention layers. `physical=False` zeros weights only;
    `physical=True` slices tensor shapes and updates config — more aggressive
    parameter savings but breaks if loaders assume original head counts.
    """
    layers = get_decoder_layers(model)
    config = model.config

    if physical:
        raise NotImplementedError(
            "Physical head removal is gated behind --physical-head-removal "
            "and not yet implemented; use the default zero-out path."
        )

    for layer_idx, kv_groups in pruned.items():
        attn = get_attention_module(layers[layer_idx])
        nh, nkv, hd = _attention_dims(attn, config)
        _zero_out_qkv_o(attn, nh, nkv, hd, kv_groups)


def run_phase(
    model: nn.Module,
    tokenizer,
    prompts: list[str],
    ratio: float = 0.20,
    importance_score_ratio: float = 1.0,
    physical: bool = False,
    verbose: bool = False,
) -> dict:
    layers = get_decoder_layers(model)
    layer_dims = []
    for layer in layers:
        if _is_standard_attention(layer):
            attn = get_attention_module(layer)
            nh, nkv, hd = _attention_dims(attn, model.config)
        else:
            nh, nkv, hd = 0, 0, 0
        layer_dims.append((nh, nkv, hd))

    params_before = sum(p.numel() for p in model.parameters())
    # Nonzero counts are only meaningful (and tractable) on plain float
    # tensors. Skip them when any bnb-4bit Linear is present — Params4bit's
    # boolean reduction would dequantize the whole model on GPU.
    has_4bit = any(is_4bit_linear(m) for m in model.modules())

    def _count_nonzero(model: nn.Module) -> int:
        if has_4bit:
            return -1
        return sum((p != 0).sum().item() for p in model.parameters())

    nonzero_before = _count_nonzero(model)
    scores = score_heads(model, tokenizer, prompts)
    pruned = select_heads_to_prune(
        scores,
        layer_dims,
        ratio,
        importance_score_ratio=importance_score_ratio,
    )
    apply_head_pruning(model, pruned, physical=physical)
    nonzero_after = _count_nonzero(model)

    if verbose:
        print(f"\nHead pruning summary (KV-group ranking, ascending importance):")
        ranked = sorted(scores, key=lambda s: s.importance)
        print(f"{'Layer':>6} {'KV grp':>7} {'Q/grp':>6} {'Score':>10}  Action")
        print("-" * 50)
        for s in ranked[:30]:
            tag = "PRUNE" if s.kv_group in pruned.get(s.layer, set()) else ""
            print(f"{s.layer:>6d} {s.kv_group:>7d} {s.n_q_heads_in_group:>6d} {s.importance:>10.4f}  {tag}")
        print(f"... (showing 30 of {len(ranked)})")

    pruned_count = sum(len(v) for v in pruned.values())
    return {
        "phase": "head_pruning",
        "ratio": ratio,
        "importance_score_ratio": importance_score_ratio,
        "physical": physical,
        "kv_groups_pruned": pruned_count,
        "per_layer_pruned": {str(k): sorted(v) for k, v in pruned.items()},
        "params_before": params_before,
        "params_after": sum(p.numel() for p in model.parameters()),
        "nonzero_before": nonzero_before if nonzero_before >= 0 else None,
        "nonzero_after": nonzero_after if nonzero_after >= 0 else None,
        "effective_reduction_pct": round((1 - nonzero_after / nonzero_before) * 100, 2)
        if (nonzero_before and nonzero_before > 0) else None,
    }
