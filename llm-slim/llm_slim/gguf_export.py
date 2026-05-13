"""GGUF export for llm-slim compressed models.

The compressed model is saved as bitsandbytes-NF4 safetensors. llama.cpp's
``convert_hf_to_gguf.py`` expects vanilla floating-point tensors, so we:

1. Stream-dequantize bnb-4bit Linear weights back to BF16, writing one
   safetensors shard at a time (peak RAM bounded by shard size, default 2 GiB).
2. Run ``convert_hf_to_gguf.py`` on the dequantized model directory to
   produce a BF16 (or F16) GGUF.
3. Optionally call ``llama-quantize`` to produce a final Q4_K_M (or other)
   GGUF — this is what fits well on a 24 GB GPU and what end users actually
   download.

Used both as a library (``export_compressed_to_gguf``) and as a CLI:

::

    llm-slim-gguf \\
        --model_path runs/qwen36-27b-bnb4-l1-10 \\
        --output qwen36-27b-slim.Q4_K_M.gguf \\
        --quant Q4_K_M
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from safetensors.torch import save_file
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


DEFAULT_LLAMA_CPP = "/root/.unsloth/llama.cpp"
DEFAULT_SHARD_BYTES = 2 * 1024 ** 3  # 2 GiB


def _sync_full_attention_interval(d: dict) -> None:
    """Re-derive full_attention_interval from layer_types after layer removal.

    After removing blocks from a hybrid SSM+attention model the periodic
    attention pattern may have changed.  convert_hf_to_gguf.py writes whatever
    full_attention_interval it finds in config.json into the GGUF metadata, and
    llama.cpp uses that value (not layer_types) to decide which blocks are SSM
    vs full-attention.  An out-of-date interval causes "missing tensor" errors.
    """
    lt = d.get("layer_types")
    if not isinstance(lt, list) or "full_attention_interval" not in d:
        return
    if not lt:
        return
    from collections import Counter
    counts = Counter(lt)
    if len(counts) < 2:
        return
    attn_type = min(counts, key=lambda t: counts[t])  # full_attention is the minority
    attn_pos = [i for i, t in enumerate(lt) if t == attn_type]
    if len(attn_pos) < 2:
        return
    gaps = [attn_pos[i + 1] - attn_pos[i] for i in range(len(attn_pos) - 1)]
    if len(set(gaps)) != 1:
        print(
            f"  [gguf_export] WARNING: non-uniform attention gaps {gaps[:8]}... "
            "— cannot update full_attention_interval. GGUF may fail to load. "
            "Re-run compression with the fixed layer_removal to get uniform groups."
        )
        return
    old = d["full_attention_interval"]
    new = gaps[0]
    if old != new:
        print(f"  [gguf_export] updating full_attention_interval: {old} → {new}")
        d["full_attention_interval"] = new


# llama-quantize types that are useful from a Q4_K_M-sized compressed BF16:
KNOWN_QUANTS = {
    "F16", "BF16", "F32",
    "Q8_0", "Q5_K_M", "Q5_K_S", "Q4_K_M", "Q4_K_S", "Q4_0",
    "Q3_K_M", "Q3_K_S", "Q2_K",
}


# Persistent buffers that some HF model classes register but that downstream
# tools (llama.cpp's GGUF converter) do not expect — these are computed at
# load time from config metadata, not stored.
_IGNORED_BUFFER_LEAVES = frozenset({
    "inv_freq", "original_inv_freq",
    "sin_cached", "cos_cached", "rotary_emb_inv_freq",
    "attention_bias", "masked_bias",  # GPT2-era leftovers
})


def _should_skip(name: str, keys_to_ignore: set[str]) -> bool:
    if name in keys_to_ignore:
        return True
    leaf = name.rsplit(".", 1)[-1]
    return leaf in _IGNORED_BUFFER_LEAVES


def _stream_dequant_state_dict(model: nn.Module, dtype: torch.dtype = torch.bfloat16):
    """Yield (name, tensor_on_cpu_in_dtype) for every parameter + persistent
    buffer the source model would normally save.

    bnb ``Params4bit`` tensors are dequantized via ``bitsandbytes.functional``;
    everything else is just cast to ``dtype`` and moved to CPU. After yielding,
    the caller is expected to drop its reference so the tensor is freeable.

    Filters out RoPE / attention-mask buffers that ``save_pretrained`` would
    skip via ``_keys_to_ignore_on_save`` — otherwise downstream tools like
    ``convert_hf_to_gguf.py`` reject them as unmapped tensors.
    """
    try:
        from bitsandbytes.functional import dequantize_4bit
        from bitsandbytes.nn import Params4bit
    except Exception as e:
        raise RuntimeError(
            "bitsandbytes is required for GGUF export of bnb-4bit models"
        ) from e

    keys_to_ignore = set(getattr(model, "_keys_to_ignore_on_save", None) or [])

    n_skipped = 0
    for name, p in model.named_parameters():
        if _should_skip(name, keys_to_ignore):
            n_skipped += 1
            continue
        if isinstance(p, Params4bit):
            t = dequantize_4bit(p.data, p.quant_state).to(dtype).contiguous().cpu()
        else:
            t = p.data.to(dtype).contiguous().cpu()
        yield name, t

    for name, b in model.named_buffers():
        if _should_skip(name, keys_to_ignore):
            n_skipped += 1
            continue
        # Don't dequantize buffers — they're already real tensors. Just CPU-cast.
        if b.dtype.is_floating_point:
            yield name, b.detach().to(dtype).contiguous().cpu()
        else:
            yield name, b.detach().contiguous().cpu()
    if n_skipped:
        print(f"  (skipped {n_skipped} computed buffers — RoPE/attention masks)")


def write_dequantized_safetensors(
    model: nn.Module,
    output_dir: Path,
    dtype: torch.dtype = torch.bfloat16,
    shard_bytes: int = DEFAULT_SHARD_BYTES,
) -> dict:
    """Stream the model's state dict into sharded safetensors.

    Returns the same ``{"metadata": {...}, "weight_map": {...}}`` index
    structure HuggingFace uses, so it loads back via ``from_pretrained``.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    weight_map: dict[str, str] = {}
    shard: dict[str, torch.Tensor] = {}
    shard_used = 0
    shard_idx = 1
    total_bytes = 0

    def _flush(idx: int) -> str:
        # Always write at least one shard; name follows HF's pattern.
        fname = f"model-{idx:05d}-of-_TOTAL_.safetensors"
        path = output_dir / fname
        save_file(shard, str(path), metadata={"format": "pt"})
        for k in shard:
            weight_map[k] = fname
        return fname

    n_seen = 0
    t0 = time.time()
    for name, tensor in _stream_dequant_state_dict(model, dtype=dtype):
        sz = tensor.numel() * tensor.element_size()
        if shard_used + sz > shard_bytes and shard:
            _flush(shard_idx)
            shard.clear()
            shard_used = 0
            shard_idx += 1
        shard[name] = tensor
        shard_used += sz
        total_bytes += sz
        n_seen += 1
        if n_seen % 100 == 0:
            print(f"  dequant: {n_seen} tensors, {total_bytes/2**30:.2f} GiB written so far"
                  f" ({(time.time()-t0):.1f}s)")

    if shard:
        _flush(shard_idx)

    total_shards = shard_idx
    # Rename shards so they say "of-N" with the correct N, and rebuild map.
    real_map: dict[str, str] = {}
    for k, fname in weight_map.items():
        i = int(fname.split("-")[1])
        new_fname = f"model-{i:05d}-of-{total_shards:05d}.safetensors"
        if fname != new_fname:
            old = output_dir / fname
            new = output_dir / new_fname
            if old.exists() and not new.exists():
                old.rename(new)
        real_map[k] = new_fname

    index = {
        "metadata": {"total_size": total_bytes},
        "weight_map": real_map,
    }
    (output_dir / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))
    print(f"  → wrote {total_shards} shard(s), {total_bytes/2**30:.2f} GiB total")
    return index


def save_dequantized_model(
    model_path: str | Path,
    output_dir: str | Path,
    dtype: torch.dtype = torch.bfloat16,
    shard_bytes: int = DEFAULT_SHARD_BYTES,
    resume: bool = True,
) -> Path:
    """Load a bnb-4bit compressed model, dequantize to ``dtype``, save as
    standard HuggingFace BF16/F16 model. Source ``config.json`` is copied
    with ``quantization_config`` stripped so the resulting dir is a
    plain HF model that ``convert_hf_to_gguf.py`` can consume.

    If ``resume=True`` and the output directory already contains a complete
    ``model.safetensors.index.json`` plus a tokenizer, the dequantization is
    skipped — useful when re-running after a downstream conversion failure.
    """
    model_path = Path(model_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if resume and (output_dir / "model.safetensors.index.json").exists() \
            and (output_dir / "config.json").exists() \
            and (output_dir / "tokenizer.json").exists():
        print(f"Resuming: {output_dir} already has dequantized weights — skipping dequant.")
        return output_dir

    print(f"Loading source model {model_path} (bnb-4bit)...")
    cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    if hasattr(cfg, "text_config"):
        for k, v in vars(cfg.text_config).items():
            if not hasattr(cfg, k):
                setattr(cfg, k, v)
    # ``device_map="auto"`` can decide to offload a mixed bnb-4bit/BF16
    # compressed model even when it fits on a single 24 GB card. bnb 4-bit
    # rejects CPU/disk dispatch, so prefer the same single-GPU placement used
    # during compression and only fall back to auto when CUDA is unavailable.
    device_map = {"": "cuda:0"} if torch.cuda.is_available() else "auto"
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        config=cfg,
        trust_remote_code=True,
        device_map=device_map,
    )
    model.eval()

    print(f"Streaming dequantized weights → {output_dir} (dtype={dtype})")
    write_dequantized_safetensors(model, output_dir, dtype=dtype, shard_bytes=shard_bytes)

    # Save tokenizer.
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    tok.save_pretrained(output_dir)

    # Save a clean config (no quantization_config; correct dtype).
    cfg_for_save = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    if hasattr(cfg_for_save, "quantization_config"):
        cfg_for_save.quantization_config = None
        try:
            del cfg_for_save.quantization_config
        except Exception:
            pass
    cfg_for_save.dtype = "bfloat16" if dtype == torch.bfloat16 else "float16"
    cfg_for_save.save_pretrained(output_dir)
    # Strip quantization_config from the on-disk JSON too if it survived.
    cj = output_dir / "config.json"
    if cj.exists():
        d = json.loads(cj.read_text())
        d.pop("quantization_config", None)
        if isinstance(d.get("text_config"), dict):
            d["text_config"].pop("quantization_config", None)
        # Ensure full_attention_interval matches layer_types (may differ after
        # layer removal in older runs that didn't update the interval in-place).
        _sync_full_attention_interval(d)
        if isinstance(d.get("text_config"), dict):
            _sync_full_attention_interval(d["text_config"])
        cj.write_text(json.dumps(d, indent=2))

    # Copy chat template + generation_config + processor configs if present.
    for extra in ("chat_template.jinja", "generation_config.json",
                  "processor_config.json"):
        src = model_path / extra
        if src.exists():
            shutil.copy(src, output_dir / extra)

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    return output_dir


def _patch_converter_for_unknown_chkhsh(
    script: Path, model_dir: Path, fallback_pre: str = "qwen35"
) -> bool:
    """If the convert script doesn't recognize this tokenizer's chkhsh, add
    a one-line mapping so subsequent runs succeed. Idempotent — returns True
    if a patch was applied, False if the script already knew the hash.
    """
    try:
        from hashlib import sha256
        from transformers import AutoTokenizer
    except Exception:
        return False
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    chktxt = (
        '\n \n\n \n\n\n \t \t\t \t\n  \n   \n    \n     \n'
        '🚀 (normal) 😶‍🌫️ (multiple emojis concatenated) ✅ '
        '🦙🦙 3 33 333 3333 33333 333333 3333333 33333333 '
        '3.3 3..3 3...3 កាន់តែពិសេសអាច😁 ?我想在apple工作1314151天～ '
        "------======= нещо на Български ''''''```````\"\"\"\""
        '......!!!!!!?????? '
        "I've been 'told he's there, 'RE you sure? 'M not sure I'll make it,"
        " 'D you like some tea? We'Ve a'lL"
    )
    chkhsh = sha256(str(tok.encode(chktxt)).encode()).hexdigest()
    src = script.read_text()
    if chkhsh in src:
        return False
    insertion = (
        f'        if chkhsh == "{chkhsh}":\n'
        f'            # auto-inserted by llm-slim-gguf for {model_dir}\n'
        f'            res = "{fallback_pre}"\n'
    )
    # Insert just before the "if res is None:" sentinel that raises.
    sentinel = "        if res is None:\n"
    if sentinel not in src:
        return False
    new_src = src.replace(sentinel, insertion + sentinel, 1)
    script.write_text(new_src)
    print(f"  patched {script.name} with chkhsh={chkhsh[:12]}... → '{fallback_pre}'")
    return True


def run_convert_to_gguf(
    bf16_model_dir: Path,
    gguf_out: Path,
    llama_cpp_dir: str = DEFAULT_LLAMA_CPP,
    outtype: str = "bf16",
    auto_patch_chkhsh: bool = True,
) -> Path:
    """Run llama.cpp's convert_hf_to_gguf.py.

    If ``auto_patch_chkhsh=True`` and the converter rejects the tokenizer
    with ``NotImplementedError: BPE pre-tokenizer was not recognized``, we
    inject the missing chkhsh → ``qwen35`` mapping into the script and retry.
    """
    script = Path(llama_cpp_dir) / "convert_hf_to_gguf.py"
    if not script.exists():
        raise FileNotFoundError(f"convert_hf_to_gguf.py not found at {script}")
    cmd = [
        sys.executable, str(script),
        str(bf16_model_dir),
        "--outfile", str(gguf_out),
        "--outtype", outtype,
    ]
    print(f"\n  $ {' '.join(cmd)}")
    proc = subprocess.run(cmd, capture_output=auto_patch_chkhsh, text=True)
    if proc.returncode == 0:
        if auto_patch_chkhsh:
            sys.stdout.write(proc.stdout or "")
            sys.stderr.write(proc.stderr or "")
        return gguf_out

    stderr = proc.stderr or ""
    if auto_patch_chkhsh and "BPE pre-tokenizer was not recognized" in stderr:
        if _patch_converter_for_unknown_chkhsh(script, bf16_model_dir):
            print("  retrying convert_hf_to_gguf.py after chkhsh patch...")
            proc = subprocess.run(cmd, check=True)
            return gguf_out

    sys.stdout.write(proc.stdout or "")
    sys.stderr.write(stderr)
    raise subprocess.CalledProcessError(proc.returncode, cmd)


def run_llama_quantize(
    src_gguf: Path,
    dst_gguf: Path,
    quant: str,
    llama_cpp_dir: str = DEFAULT_LLAMA_CPP,
) -> Path:
    """Run llama-quantize to produce a Q4_K_M (or other) GGUF."""
    binary = Path(llama_cpp_dir) / "build" / "bin" / "llama-quantize"
    if not binary.exists():
        raise FileNotFoundError(f"llama-quantize not found at {binary}")
    cmd = [str(binary), str(src_gguf), str(dst_gguf), quant]
    print(f"\n  $ {' '.join(cmd)}")
    subprocess.run(cmd, check=True)
    return dst_gguf


def export_compressed_to_gguf(
    model_path: str | Path,
    output: str | Path,
    *,
    quant: str = "Q4_K_M",
    intermediate_dir: str | Path | None = None,
    keep_intermediate: bool = False,
    llama_cpp_dir: str = DEFAULT_LLAMA_CPP,
    intermediate_outtype: str = "bf16",
) -> Path:
    """Convert an llm-slim compressed bnb-4bit model directly to a GGUF.

    Returns the path of the final GGUF file.
    """
    model_path = Path(model_path)
    output = Path(output)
    if quant.upper() not in KNOWN_QUANTS:
        raise ValueError(f"Unknown quant {quant!r}. Known: {sorted(KNOWN_QUANTS)}")
    quant = quant.upper()

    if intermediate_dir is None:
        intermediate_dir = output.parent / f"{output.stem}.bf16-hf"
    intermediate_dir = Path(intermediate_dir)

    bf16_gguf = output.parent / f"{output.stem}.bf16.gguf"

    save_dequantized_model(
        model_path,
        intermediate_dir,
        dtype=torch.bfloat16 if intermediate_outtype == "bf16" else torch.float16,
    )
    run_convert_to_gguf(
        intermediate_dir,
        bf16_gguf,
        llama_cpp_dir=llama_cpp_dir,
        outtype=intermediate_outtype,
    )

    if quant in ("BF16", "F16", "F32") and quant.lower() == intermediate_outtype.lower():
        if bf16_gguf != output:
            bf16_gguf.rename(output)
        final = output
    else:
        final = run_llama_quantize(bf16_gguf, output, quant, llama_cpp_dir=llama_cpp_dir)
        if not keep_intermediate:
            try:
                bf16_gguf.unlink()
            except FileNotFoundError:
                pass

    if not keep_intermediate:
        shutil.rmtree(intermediate_dir, ignore_errors=True)

    sz_gb = output.stat().st_size / 2**30
    print(f"\n✅ GGUF ready: {output}  ({sz_gb:.2f} GiB, {quant})")
    return output


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="llm-slim-gguf",
        description="Convert an llm-slim compressed (bnb-4bit) model to GGUF.",
    )
    p.add_argument("--model_path", required=True,
                   help="Path to the llm-slim output directory")
    p.add_argument("--output", required=True,
                   help="Output GGUF file path")
    p.add_argument("--quant", default="Q4_K_M",
                   help=f"Final quantization ({', '.join(sorted(KNOWN_QUANTS))})")
    p.add_argument("--intermediate-dir", default=None,
                   help="Where to write the dequantized BF16 model "
                        "(default: alongside the output)")
    p.add_argument("--keep-intermediate", action="store_true",
                   help="Keep BF16 dir + BF16 GGUF after producing the "
                        "final quantized GGUF")
    p.add_argument("--llama-cpp-dir", default=DEFAULT_LLAMA_CPP,
                   help="Path to llama.cpp checkout containing "
                        "convert_hf_to_gguf.py and build/bin/llama-quantize")
    p.add_argument("--intermediate-outtype", default="bf16", choices=["bf16", "f16"],
                   help="Type of the intermediate GGUF before quantization")
    args = p.parse_args(argv)

    export_compressed_to_gguf(
        args.model_path,
        args.output,
        quant=args.quant,
        intermediate_dir=args.intermediate_dir,
        keep_intermediate=args.keep_intermediate,
        llama_cpp_dir=args.llama_cpp_dir,
        intermediate_outtype=args.intermediate_outtype,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
