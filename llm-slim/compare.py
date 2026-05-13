"""Side-by-side comparison: original Qwen3.6-27B vs llm-slim Phase-1-compressed.

Both models are loaded in bnb-4bit (the only way the 27B fits on a 3090) so the
comparison isolates the effect of layer removal, not quantization.
"""

import gc
import json
import os
import subprocess
import time

import torch
from transformers import (
    AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
)

ORIGINAL = "/root/models/Qwen3.6-27B"
COMPRESSED = "/root/llm_reversing/llm-slim/runs/qwen36-27b-bnb4-l1-10"

PROMPTS = [
    "Write a Python function that reverses a linked list iteratively.",
    "Explain the difference between a stack and a queue with code examples.",
    "What is the time complexity of mergesort and why?",
    "Implement a LRU cache from scratch in any language.",
]
MAX_NEW = 200


def disk_bytes(path: str) -> int:
    out = subprocess.check_output(["du", "-sb", path]).decode()
    return int(out.split()[0])


def fmt_gb(n: int) -> str:
    return f"{n / 2**30:.2f} GiB"


def load_model(path: str):
    cfg = AutoConfig.from_pretrained(path, trust_remote_code=True)
    if hasattr(cfg, "text_config"):
        for k, v in vars(cfg.text_config).items():
            if not hasattr(cfg, k):
                setattr(cfg, k, v)

    # The compressed model already carries quantization_config in its saved
    # config. The original BF16 model needs us to apply bnb-4bit at load time
    # to fit on the 3090.
    has_quant = getattr(cfg, "quantization_config", None) is not None
    kwargs = {"trust_remote_code": True, "device_map": "auto"}
    if not has_quant:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )

    t0 = time.time()
    m = AutoModelForCausalLM.from_pretrained(path, config=cfg, **kwargs)
    m.eval()
    load_time = time.time() - t0
    return m, load_time, cfg


def generate(model, tok, prompt, max_new=MAX_NEW):
    text = tok.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
    )
    ids = tok(text, return_tensors="pt").to(0)
    t0 = time.time()
    with torch.no_grad():
        out = model.generate(
            **ids,
            max_new_tokens=max_new,
            do_sample=False,
            pad_token_id=tok.pad_token_id or tok.eos_token_id,
        )
    dt = time.time() - t0
    new_n = out.shape[1] - ids["input_ids"].shape[1]
    text_out = tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)
    return text_out, new_n, dt


def measure(label: str, path: str):
    print(f"\n{'='*70}")
    print(f"### {label}: {path}")
    print(f"{'='*70}")

    disk = disk_bytes(path)
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)

    torch.cuda.reset_peak_memory_stats(0)
    free_before, total = torch.cuda.mem_get_info(0)

    model, load_time, cfg = load_model(path)

    free_after, _ = torch.cuda.mem_get_info(0)
    vram_resident = total - free_after
    n_layers = (
        cfg.text_config.num_hidden_layers if hasattr(cfg, "text_config")
        else cfg.num_hidden_layers
    )
    n_params = sum(p.numel() for p in model.parameters())

    info = {
        "label": label,
        "path": path,
        "n_layers": n_layers,
        "param_count_reported": n_params,
        "disk_bytes": disk,
        "load_seconds": round(load_time, 1),
        "vram_post_load_bytes": vram_resident,
    }
    print(f"  layers:                 {n_layers}")
    print(f"  reported param count:   {n_params:,}")
    print(f"  on-disk size:           {fmt_gb(disk)}")
    print(f"  load time:              {load_time:.1f}s")
    print(f"  GPU resident after load:{fmt_gb(vram_resident)} / {fmt_gb(total)}")

    outputs = []
    total_tok = 0
    total_dt = 0.0
    print(f"\n  Running {len(PROMPTS)} prompts...")
    for prompt in PROMPTS:
        text, n, dt = generate(model, tok, prompt)
        outputs.append({"prompt": prompt, "response": text, "tokens": n, "seconds": dt})
        total_tok += n
        total_dt += dt
        print(f"    [{n} tok in {dt:.1f}s = {n/dt:.2f} tok/s]  {prompt[:55]}...")

    info["total_generated_tokens"] = total_tok
    info["total_generation_seconds"] = round(total_dt, 1)
    info["throughput_tok_per_s"] = round(total_tok / total_dt, 2)
    info["peak_vram_bytes"] = torch.cuda.max_memory_allocated(0)
    info["outputs"] = outputs

    del model
    torch.cuda.empty_cache()
    gc.collect()
    return info


orig = measure("ORIGINAL", ORIGINAL)
comp = measure("COMPRESSED", COMPRESSED)

# Comparison table.
print(f"\n\n{'='*70}")
print("COMPARISON")
print(f"{'='*70}")
header = f"{'Metric':<32}{'Original':>18}{'Compressed':>18}{'Δ':>10}"
print(header)
print("-" * len(header))


def row(name, a, b, fmt=lambda x: x):
    delta = ""
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and a:
        delta = f"{(b - a) / a * 100:+.1f}%"
    print(f"{name:<32}{fmt(a):>18}{fmt(b):>18}{delta:>10}")


def gb(n): return f"{n/2**30:.2f} GiB"
def fnum(n): return f"{n:,}"

row("Decoder layers", orig["n_layers"], comp["n_layers"], fnum)
row("Params (reported)", orig["param_count_reported"], comp["param_count_reported"], fnum)
row("On-disk size", orig["disk_bytes"], comp["disk_bytes"], gb)
row("Load time (s)", orig["load_seconds"], comp["load_seconds"], lambda x: f"{x:.1f}")
row("GPU resident after load", orig["vram_post_load_bytes"], comp["vram_post_load_bytes"], gb)
row("Peak VRAM during gen", orig["peak_vram_bytes"], comp["peak_vram_bytes"], gb)
row("Throughput (tok/s)", orig["throughput_tok_per_s"], comp["throughput_tok_per_s"], lambda x: f"{x:.2f}")
row("Total gen time (s)", orig["total_generation_seconds"], comp["total_generation_seconds"], lambda x: f"{x:.1f}")

# Side-by-side outputs.
print(f"\n\n{'='*70}")
print("SIDE-BY-SIDE OUTPUTS")
print(f"{'='*70}")
for o, c in zip(orig["outputs"], comp["outputs"]):
    assert o["prompt"] == c["prompt"]
    print(f"\n--- PROMPT ---\n{o['prompt']}\n")
    print(f"--- ORIGINAL ({o['tokens']} tok / {o['seconds']:.1f}s) ---")
    print(o["response"])
    print(f"\n--- COMPRESSED ({c['tokens']} tok / {c['seconds']:.1f}s) ---")
    print(c["response"])
    print()

# Save full results.
out_json = "/root/llm_reversing/llm-slim/runs/comparison_27b.json"
with open(out_json, "w") as f:
    json.dump({"original": orig, "compressed": comp}, f, indent=2)
print(f"\nFull results JSON: {out_json}")
