"""Helpers for editing bnb-4bit Linear modules in place.

Phase 2 (head pruning) and Phase 3 (LASER) both need to read a Linear's full
weight tensor as a regular float matrix, modify it (zero out rows, do SVD),
and write the result back. With bitsandbytes-NF4 weights, the storage is
``Params4bit`` (packed int4 + per-block scales) — we can't just index/slice.

Strategy: dequantize to BF16, modify, then **replace** the ``Linear4bit``
with a plain ``nn.Linear`` holding the modified BF16 weight. This way:

- The compressed model is still saveable via ``save_pretrained`` — bnb saves
  un-touched Linear4bit modules in NF4 format, and standard nn.Linear modules
  as normal BF16 tensors. The on-disk file is a mix that transformers loads
  correctly.
- Modifications carry no extra quantization noise on top of the source NF4
  rounding.
- Disk size grows slightly (only for the modules we actually modified).

If you'd rather keep storage uniform, ``requantize_to_4bit`` rebuilds a
``Linear4bit`` from a float weight — but each round-trip adds NF4 rounding
noise, so we don't do this by default.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def is_4bit_linear(mod: nn.Module) -> bool:
    """True iff this is a bitsandbytes Linear4bit (NF4 / FP4)."""
    try:
        from bitsandbytes.nn import Linear4bit
    except Exception:
        return False
    return isinstance(mod, Linear4bit)


def dequantize_weight(linear: nn.Module) -> torch.Tensor:
    """Return the linear's weight as a contiguous BF16 tensor on its device.

    Works for both ``nn.Linear`` (just casts) and bnb ``Linear4bit``.
    """
    w = linear.weight
    if is_4bit_linear(linear):
        from bitsandbytes.functional import dequantize_4bit
        # bnb's quant_state lives on the parameter; dequant_4bit returns a
        # tensor on the same device as the input.
        deq = dequantize_4bit(w.data, w.quant_state)
        return deq.to(torch.bfloat16).contiguous()
    return w.data.to(torch.bfloat16).contiguous()


def replace_with_bf16_linear(
    parent: nn.Module,
    attr: str,
    new_weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> nn.Linear:
    """Replace ``parent.<attr>`` with a plain ``nn.Linear`` carrying
    ``new_weight`` (and optional ``bias``). The replacement lives on the
    same device as the original.

    Returns the freshly installed ``nn.Linear`` (so callers can keep editing
    it if needed).
    """
    old: nn.Module = getattr(parent, attr)
    out_features, in_features = new_weight.shape
    has_bias = bias is not None or (
        not is_4bit_linear(old) and getattr(old, "bias", None) is not None
    )
    device = new_weight.device
    new_lin = nn.Linear(in_features, out_features, bias=has_bias,
                        device=device, dtype=new_weight.dtype)
    with torch.no_grad():
        new_lin.weight.copy_(new_weight)
        if has_bias:
            if bias is not None:
                new_lin.bias.copy_(bias.to(device=device, dtype=new_weight.dtype))
            elif getattr(old, "bias", None) is not None:
                new_lin.bias.copy_(old.bias.data.to(device=device, dtype=new_weight.dtype))
    setattr(parent, attr, new_lin)
    return new_lin


def replace_with_4bit_linear(
    parent: nn.Module,
    attr: str,
    new_weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    compute_dtype: torch.dtype = torch.bfloat16,
) -> nn.Module:
    """Drop-in replacement for ``replace_with_bf16_linear`` that re-quantizes
    ``new_weight`` back to NF4 (matching bnb's default 27B-on-3090 path).

    Use this when the original module was bnb 4-bit and we need to keep the
    GPU footprint comparable — a fresh BF16 Linear takes ~4× the memory of
    the original 4-bit storage, which OOMs after a handful of replacements.
    """
    try:
        from bitsandbytes.nn import Linear4bit
    except Exception as e:
        raise RuntimeError("bitsandbytes is required to install a 4-bit Linear") from e

    out_features, in_features = new_weight.shape
    has_bias = bias is not None
    device = new_weight.device

    new_lin = Linear4bit(
        in_features, out_features,
        bias=has_bias,
        compute_dtype=compute_dtype,
        quant_type="nf4",
        compress_statistics=True,
    )
    # Linear4bit lazily quantizes its `.weight.data` on first `.cuda()` /
    # device move. Set the weight tensor to our edited float weight, then
    # move to device — bnb does the quantization for us.
    new_lin.weight = type(new_lin.weight)(
        new_weight.detach().to(torch.float16).contiguous(),
        requires_grad=False,
        quant_type="nf4",
    )
    if has_bias:
        new_lin.bias = nn.Parameter(
            bias.detach().to(compute_dtype).contiguous(), requires_grad=False
        )
    new_lin = new_lin.to(device)
    setattr(parent, attr, new_lin)
    return new_lin


def get_bias(linear: nn.Module) -> torch.Tensor | None:
    """Return the linear's bias as a regular tensor (BF16) if present, else None.

    bnb Linear4bit keeps bias as a normal nn.Parameter, so this works for both
    ``nn.Linear`` and ``Linear4bit``.
    """
    b = getattr(linear, "bias", None)
    if b is None:
        return None
    return b.data.to(torch.bfloat16).contiguous()
