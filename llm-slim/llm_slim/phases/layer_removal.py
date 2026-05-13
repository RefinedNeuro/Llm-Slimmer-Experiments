"""Phase 1 — Block Influence layer removal.

For each transformer decoder block we score:
    BI(layer, prompt) = 1 - cos_sim(input_hidden, output_hidden)
A BI ≈ 0 layer barely changed the signal — safe to drop. We average BI across
all prompts, then remove the bottom `ratio` fraction (excluding the first/last
two layers for architectural safety).
"""

from __future__ import annotations

import gc
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from ..model_utils import get_decoder_layers, set_decoder_layers, format_prompt


def _full_attn_type(layer_types: list[str]) -> str | None:
    """Return the full-attention type string (the minority type in layer_types).

    Hybrid models like Qwen3.5/3.6 have e.g. 3× 'linear_attention' followed
    by 1× 'full_attention' per period, so 'full_attention' is the minority.
    Returns None when layer_types has fewer than 2 distinct values.
    """
    from collections import Counter
    counts = Counter(layer_types)
    if len(counts) < 2:
        return None
    return min(counts, key=lambda t: counts[t])


@dataclass
class BIResult:
    layer_idx: int
    mean_bi: float
    std_bi: float
    n_samples: int


def _hidden_state_from(x):
    """Decoder blocks may receive/return either a Tensor or a tuple
    (hidden_states, ...). Normalize to the hidden-states tensor."""
    if isinstance(x, tuple):
        return x[0]
    return x


def _flatten(t: torch.Tensor) -> torch.Tensor:
    """[batch, seq, hidden] -> [batch*seq, hidden] for cosine similarity."""
    return t.detach().reshape(-1, t.shape[-1]).float()


def score_block_influence(
    model: nn.Module,
    tokenizer,
    prompts: list[str],
    max_new_tokens: int = 0,
) -> list[BIResult]:
    """Returns one BIResult per layer, indexed in original order."""
    layers = get_decoder_layers(model)
    n = len(layers)
    sums = [0.0] * n
    sumsq = [0.0] * n
    counts = [0] * n

    # Per-prompt buffers — populated by hooks then drained.
    cache_in: dict[int, torch.Tensor] = {}

    pre_handles, post_handles = [], []

    def make_pre(idx):
        def hook(_module, args, kwargs=None):
            x = args[0] if args else kwargs.get("hidden_states")
            cache_in[idx] = _hidden_state_from(x)
        return hook

    def make_post(idx):
        def hook(_module, _args, output):
            if idx not in cache_in:
                return
            in_h = _flatten(cache_in.pop(idx))
            out_h = _flatten(_hidden_state_from(output))
            # Mean cosine similarity across all (batch*seq) tokens in the prompt.
            cos = F.cosine_similarity(in_h, out_h, dim=-1)
            bi = (1.0 - cos.mean()).item()
            sums[idx] += bi
            sumsq[idx] += bi * bi
            counts[idx] += 1
        return hook

    for i, layer in enumerate(layers):
        pre_handles.append(layer.register_forward_pre_hook(make_pre(i), with_kwargs=True))
        post_handles.append(layer.register_forward_hook(make_post(i)))

    try:
        device = next(model.parameters()).device
        for prompt in tqdm(prompts, desc="BI scoring"):
            text = format_prompt(tokenizer, prompt)
            inputs = tokenizer(
                text, return_tensors="pt", truncation=True,
                max_length=getattr(model.config, "max_position_embeddings", 4096) // 2,
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.no_grad():
                if max_new_tokens > 0:
                    model.generate(
                        **inputs,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                    )
                else:
                    model(**inputs)
            cache_in.clear()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()
    finally:
        for h in pre_handles + post_handles:
            h.remove()

    results = []
    for i in range(n):
        if counts[i] == 0:
            results.append(BIResult(i, float("inf"), 0.0, 0))
            continue
        mean = sums[i] / counts[i]
        var = max(0.0, sumsq[i] / counts[i] - mean * mean)
        results.append(BIResult(i, mean, var ** 0.5, counts[i]))
    return results


def select_layers_to_remove(
    scores: list[BIResult],
    ratio: float,
    bi_score_ratio: float = 1.0,
    protect_edges: int = 2,
    layer_types: list[str] | None = None,
) -> list[int]:
    """Pick the lowest-BI layers, excluding the first/last `protect_edges`.

    For hybrid SSM+attention models (``layer_types`` provided), layers are
    grouped by attention period and only *complete groups* are removed so that
    the periodic ``full_attention_interval`` pattern is preserved in the
    exported GGUF.  ``protect_edges`` is interpreted as the number of period
    groups to keep at each end.
    """
    n = len(scores)
    n_remove = int(n * ratio)
    if n_remove == 0:
        return []

    bi_score_ratio = max(0.0, min(1.0, bi_score_ratio))

    def conservative_score(s: BIResult) -> float:
        # Mean BI is the estimated layer influence; std_bi makes the selector
        # treat high-variance low-BI layers as less confidently removable.
        return s.mean_bi + s.std_bi

    def within_score_budget(items: list[BIResult]) -> list[BIResult]:
        if not items or bi_score_ratio >= 1.0:
            return items
        vals = [conservative_score(s) for s in items]
        low, high = min(vals), max(vals)
        if high <= low:
            return items
        cutoff = low + (high - low) * bi_score_ratio
        return [s for s in items if conservative_score(s) <= cutoff]

    if layer_types is not None:
        attn_type = _full_attn_type(layer_types)
        attn_pos = [i for i, t in enumerate(layer_types) if t == attn_type] if attn_type else []
        if len(attn_pos) >= 2:
            # Build groups: each starts at an attention block.
            groups: list[list[int]] = []
            for gi, start in enumerate(attn_pos):
                end = attn_pos[gi + 1] if gi + 1 < len(attn_pos) else n
                groups.append(list(range(start, end)))

            # Protect first/last protect_edges groups (not individual layers).
            inner = groups[protect_edges: len(groups) - protect_edges]
            if inner:
                def group_score(grp: list[int]) -> float:
                    return sum(conservative_score(scores[i]) for i in grp) / len(grp)

                scored = sorted(inner, key=group_score)
                if bi_score_ratio < 1.0:
                    vals = [group_score(grp) for grp in scored]
                    low, high = min(vals), max(vals)
                    if high > low:
                        cutoff = low + (high - low) * bi_score_ratio
                        scored = [grp for grp in scored if group_score(grp) <= cutoff]
                to_remove: list[int] = []
                for grp in scored:
                    if len(to_remove) >= n_remove:
                        break
                    to_remove.extend(grp)
                actual = len(to_remove)
                if actual != n_remove:
                    print(
                        f"  [layer_removal] hybrid model: removing {actual} layers "
                        f"({len(to_remove) // len(groups[0])} complete period groups) "
                        f"instead of {n_remove} to preserve full_attention_interval"
                    )
                return sorted(to_remove)

    # Default: individual layer selection for non-hybrid models.
    candidates = [s for s in scores if protect_edges <= s.layer_idx < n - protect_edges]
    candidates = within_score_budget(candidates)
    candidates.sort(key=lambda s: (conservative_score(s), s.mean_bi))
    return sorted(s.layer_idx for s in candidates[:n_remove])


def apply_layer_removal(model: nn.Module, indices_to_remove: list[int]) -> None:
    """Drop the listed layers from the decoder layer list and update config.

    For hybrid architectures (e.g. Qwen3.5/3.6 with `layer_types` mixing
    `linear_attention` and `full_attention`), also slice the `layer_types` list
    so it stays the same length as `num_hidden_layers` — otherwise the config
    validator rejects save_pretrained.
    """
    if not indices_to_remove:
        return
    layers = get_decoder_layers(model)
    n_before = len(layers)
    remove_set = set(indices_to_remove)
    keep_idx = [i for i in range(n_before) if i not in remove_set]
    keep = nn.ModuleList([layers[i] for i in keep_idx])
    set_decoder_layers(model, keep)

    # Renumber `layer_idx` attributes on surviving blocks and their submodules.
    # The KV/SSM cache indexes into a list sized by `num_hidden_layers`, so any
    # stale index from before removal will overflow.
    for new_idx, layer in enumerate(keep):
        for mod in layer.modules():
            if hasattr(mod, "layer_idx"):
                try:
                    setattr(mod, "layer_idx", new_idx)
                except Exception:
                    pass

    def _patch(cfg):
        if hasattr(cfg, "num_hidden_layers"):
            cfg.num_hidden_layers = len(keep)
        # Hybrid arch: keep only the layer_types entries we still have.
        if hasattr(cfg, "layer_types") and isinstance(cfg.layer_types, list) \
                and len(cfg.layer_types) == n_before:
            cfg.layer_types = [cfg.layer_types[i] for i in keep_idx]
        # Recompute full_attention_interval from the surviving layer_types so
        # convert_hf_to_gguf.py writes the correct value and llama.cpp can
        # determine block types without mismatches.
        lt = getattr(cfg, "layer_types", None)
        if isinstance(lt, list) and hasattr(cfg, "full_attention_interval"):
            attn_type = _full_attn_type(lt)
            attn_pos = [i for i, t in enumerate(lt) if t == attn_type] if attn_type else []
            if len(attn_pos) >= 2:
                gaps = [attn_pos[i + 1] - attn_pos[i] for i in range(len(attn_pos) - 1)]
                if len(set(gaps)) == 1:
                    cfg.full_attention_interval = gaps[0]
                else:
                    print(
                        "  [layer_removal] WARNING: non-uniform attention gaps after "
                        f"removal {gaps[:8]}... — full_attention_interval NOT updated. "
                        "Re-export to GGUF will fail. Use group-based removal."
                    )

    _patch(model.config)
    if hasattr(model.config, "text_config"):
        _patch(model.config.text_config)


def print_bi_table(scores: list[BIResult], removed: list[int]) -> None:
    removed_set = set(removed)
    ranked = sorted(scores, key=lambda s: s.mean_bi)
    print(f"\n{'Layer':>6} {'Mean BI':>10} {'Std BI':>10}  Action")
    print("-" * 44)
    for s in ranked:
        action = "REMOVE" if s.layer_idx in removed_set else ""
        print(f"{s.layer_idx:>6d} {s.mean_bi:>10.4f} {s.std_bi:>10.4f}  {action}")
    print("-" * 44)


def run_phase(
    model: nn.Module,
    tokenizer,
    prompts: list[str],
    ratio: float = 0.25,
    bi_score_ratio: float = 1.0,
    verbose: bool = False,
) -> dict:
    """Compute BI, drop bottom `ratio` of layers, return phase summary."""
    layers_before = len(get_decoder_layers(model))
    params_before = sum(p.numel() for p in model.parameters())

    scores = score_block_influence(model, tokenizer, prompts)
    cfg = model.config
    layer_types = (
        getattr(cfg, "layer_types", None)
        or getattr(getattr(cfg, "text_config", None), "layer_types", None)
    )
    to_remove = select_layers_to_remove(
        scores,
        ratio,
        bi_score_ratio=bi_score_ratio,
        layer_types=layer_types,
    )
    if verbose:
        print_bi_table(scores, to_remove)

    apply_layer_removal(model, to_remove)
    layers_after = len(get_decoder_layers(model))
    params_after = sum(p.numel() for p in model.parameters())

    return {
        "phase": "layer_removal",
        "ratio": ratio,
        "bi_score_ratio": bi_score_ratio,
        "layers_before": layers_before,
        "layers_after": layers_after,
        "removed_indices": to_remove,
        "params_before": params_before,
        "params_after": params_after,
        "param_reduction_pct": round((1 - params_after / params_before) * 100, 2) if params_before else 0.0,
        "bi_scores": [
            {"layer": s.layer_idx, "mean_bi": s.mean_bi, "std_bi": s.std_bi}
            for s in scores
        ],
    }
