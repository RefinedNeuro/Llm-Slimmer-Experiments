"""Phase 3 — LASER (Layer-Selective Rank Reduction).

We SVD-factor the MLP and o_proj weights of the *latter half* of the layers and
keep only the top-k singular components. Counterintuitively, dropping the
high-order components frequently *improves* downstream behavior on the use-case
prompts (the high-order modes encode pretraining noise).

By default the reconstructed W = (U_k Σ_k) Vᴴ_k replaces the original tensor in
place — same shape, lower effective rank, no parameter savings on disk. With
`--laser-factorize` we instead replace the Linear with a stacked (down→up) pair
that physically halves storage when k < min(out, in)/2.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from tqdm import tqdm

from ..model_utils import get_decoder_layers, get_attention_module, get_mlp_module
from ..bnb_helpers import (
    is_4bit_linear,
    dequantize_weight,
    get_bias,
    replace_with_bf16_linear,
)


MLP_TARGETS = ("down_proj", "up_proj", "gate_proj")
ATTN_TARGETS = ("o_proj",)


class FactorizedLinear(nn.Module):
    """A·B replacement for a Linear that's been LASER-factored.

    Original W is (out, in). We store down: (rank, in) and up: (out, rank) so
    forward(x) = up(down(x)) and parameter count is rank*(out+in) instead of
    out*in. Bias (if any) lives on `up`.
    """

    def __init__(self, in_features: int, rank: int, out_features: int, has_bias: bool):
        super().__init__()
        self.down = nn.Linear(in_features, rank, bias=False)
        self.up = nn.Linear(rank, out_features, bias=has_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(self.down(x))


def _svd_truncate(W: torch.Tensor, rank: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return U_k, S_k, Vh_k (all on same device, fp32)."""
    W32 = W.detach().float()
    U, S, Vh = torch.linalg.svd(W32, full_matrices=False)
    return U[:, :rank], S[:rank], Vh[:rank, :]


def _rank_from_fraction(n_singular: int, fraction: float, min_rank: int = 8) -> int:
    return max(min_rank, min(n_singular, int(n_singular * fraction)))


def _rank_from_energy(S: torch.Tensor, threshold: float, min_rank: int = 8) -> int:
    energy = (S ** 2).cumsum(0) / (S ** 2).sum()
    idx = int(torch.searchsorted(energy, torch.tensor(threshold, device=energy.device)).item())
    return max(min_rank, min(len(S), idx + 1))


def _laser_apply_inplace(parent: nn.Module, attr: str, rank: int) -> dict:
    """Reconstruct W ≈ (U Σ) Vᴴ with truncated rank, write back into the module.

    For bnb 4-bit Linears we dequantize first, do SVD, then **replace** the
    Linear4bit with a plain ``nn.Linear`` carrying the rank-reduced BF16
    weight. For regular Linears we do an in-place ``copy_``.
    """
    linear: nn.Module = getattr(parent, attr)
    W = dequantize_weight(linear)
    U, S, Vh = _svd_truncate(W, rank)
    W_new = (U * S.unsqueeze(0)) @ Vh

    if is_4bit_linear(linear):
        replace_with_bf16_linear(parent, attr, W_new.to(torch.bfloat16),
                                 bias=get_bias(linear))
    else:
        linear.weight.data.copy_(W_new.to(linear.weight.dtype))
    return {"orig_rank": min(W.shape), "new_rank": rank, "factorized": False}


def _laser_factorize(parent: nn.Module, attr: str, rank: int) -> dict:
    linear: nn.Module = getattr(parent, attr)
    W = dequantize_weight(linear)
    out_f, in_f = W.shape
    bias = get_bias(linear)
    has_bias = bias is not None
    target_dtype = torch.bfloat16
    U, S, Vh = _svd_truncate(W, rank)
    A = (U * S.unsqueeze(0)).to(target_dtype)   # (out, rank)
    B = Vh.to(target_dtype)                     # (rank, in)

    device = (linear.weight.device if hasattr(linear, "weight") else
              next(linear.parameters()).device)
    fl = FactorizedLinear(in_f, rank, out_f, has_bias).to(device, dtype=target_dtype)
    with torch.no_grad():
        fl.up.weight.copy_(A)
        fl.down.weight.copy_(B)
        if has_bias:
            fl.up.bias.copy_(bias.to(device=device, dtype=target_dtype))
    setattr(parent, attr, fl)
    return {
        "orig_rank": min(out_f, in_f),
        "new_rank": rank,
        "factorized": True,
        "params_saved": out_f * in_f - rank * (out_f + in_f) - (out_f if has_bias else 0),
    }


def run_phase(
    model: nn.Module,
    rank_fraction: float = 0.85,
    adaptive: bool = False,
    energy_threshold: float = 0.99,
    factorize: bool = False,
    include_attn_o: bool = True,
    verbose: bool = False,
) -> dict:
    layers = get_decoder_layers(model)
    n = len(layers)
    start = n // 2
    params_before = sum(p.numel() for p in model.parameters())
    log: list[dict] = []

    for layer_idx in tqdm(range(start, n), desc="LASER"):
        layer = layers[layer_idx]
        targets: list[tuple[nn.Module, str]] = []

        # We accept either nn.Linear or bnb Linear4bit as a target. Both
        # have a (out, in) ``.weight``; the difference is handled by
        # the helpers in bnb_helpers.
        def _is_lin(m):
            return isinstance(m, nn.Linear) or is_4bit_linear(m)

        try:
            mlp = get_mlp_module(layer)
        except RuntimeError:
            mlp = None
        if mlp is not None:
            for name in MLP_TARGETS:
                if hasattr(mlp, name) and _is_lin(getattr(mlp, name)):
                    targets.append((mlp, name))

        if include_attn_o:
            try:
                attn = get_attention_module(layer)
            except RuntimeError:
                attn = None
            if attn is not None:
                for name in ATTN_TARGETS:
                    if hasattr(attn, name) and _is_lin(getattr(attn, name)):
                        targets.append((attn, name))

        for parent, attr in targets:
            linear: nn.Module = getattr(parent, attr)
            W = dequantize_weight(linear)
            n_sv = min(W.shape)
            if adaptive:
                # Need S to pick the rank; do a single SVD and reuse it.
                _U, S, _Vh = _svd_truncate(W, n_sv)
                rank = _rank_from_energy(S, energy_threshold)
            else:
                rank = _rank_from_fraction(n_sv, rank_fraction)

            if factorize:
                info = _laser_factorize(parent, attr, rank)
            else:
                info = _laser_apply_inplace(parent, attr, rank)
            info["layer"] = layer_idx
            info["module"] = attr
            log.append(info)
            if verbose:
                print(f"  L{layer_idx} {attr}: {info['orig_rank']} → {info['new_rank']}"
                      f" ({'factorized' if info['factorized'] else 'rank-reduced in place'})")

    params_after = sum(p.numel() for p in model.parameters())
    return {
        "phase": "laser",
        "rank_fraction": rank_fraction,
        "adaptive": adaptive,
        "energy_threshold": energy_threshold if adaptive else None,
        "factorize": factorize,
        "layers_touched": list(range(start, n)),
        "params_before": params_before,
        "params_after": params_after,
        "param_reduction_pct": round((1 - params_after / params_before) * 100, 2)
        if params_before else 0.0,
        "matrices_processed": len(log),
        "details": log,
    }
