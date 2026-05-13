"""Compute true logical parameter counts (un-packing bnb-4bit) for orig vs compressed."""

import torch
from transformers import AutoConfig, AutoModelForCausalLM, BitsAndBytesConfig

PATHS = {
    "Original (Qwen3.6-27B BF16 source, loaded in bnb-4bit)": "/root/models/Qwen3.6-27B",
    "Compressed (llm-slim Phase-1, saved bnb-4bit)":           "/root/llm_reversing/llm-slim/runs/qwen36-27b-bnb4-l1-10",
}


def load(path):
    cfg = AutoConfig.from_pretrained(path, trust_remote_code=True)
    if hasattr(cfg, "text_config"):
        for k, v in vars(cfg.text_config).items():
            if not hasattr(cfg, k):
                setattr(cfg, k, v)
    kwargs = {"trust_remote_code": True, "device_map": "auto"}
    if getattr(cfg, "quantization_config", None) is None:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
    return AutoModelForCausalLM.from_pretrained(path, config=cfg, **kwargs)


def count(model):
    """Return (logical_params, packed_params, breakdown_dict)."""
    try:
        from bitsandbytes.nn import Params4bit
    except Exception:
        Params4bit = None

    logical = 0
    packed = 0
    by_kind = {"Params4bit (unpacked ×2)": 0, "BF16/FP16/FP32 normal": 0}

    for name, p in model.named_parameters():
        n_packed = p.numel()
        packed += n_packed
        if Params4bit is not None and isinstance(p, Params4bit):
            # bnb-NF4 packs 2 weights per byte (uint8 storage). Logical = ×2.
            n_logical = n_packed * 2
            by_kind["Params4bit (unpacked ×2)"] += n_logical
        else:
            n_logical = n_packed
            by_kind["BF16/FP16/FP32 normal"] += n_logical
        logical += n_logical
    return logical, packed, by_kind


for label, path in PATHS.items():
    print(f"\n=== {label} ===")
    print(f"  path: {path}")
    m = load(path)
    logical, packed, kinds = count(m)
    print(f"  logical params:   {logical:,}  ({logical/1e9:.3f} B)")
    print(f"  packed numel():   {packed:,}  ({packed/1e9:.3f} B)  [misleading]")
    for k, v in kinds.items():
        print(f"    {k}: {v:,}  ({v/1e9:.3f} B)")
    del m
    torch.cuda.empty_cache()
