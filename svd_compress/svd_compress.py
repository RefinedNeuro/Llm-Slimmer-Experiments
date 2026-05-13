"""
SVD Compression for Qwen3.6-27B-FP8
Decomposes linear layers into low-rank approximations (A @ B).
Processes one shard at a time on CPU to stay within 24GB VRAM.

Usage:
    python svd_compress.py \
        --model_path /root/models/Qwen3.6-27B-FP8 \
        --output_path /root/models/Qwen3.6-27B-FP8-svd \
        --rank_ratio 0.25 \
        --target_modules q_proj k_proj v_proj o_proj gate_proj up_proj down_proj
"""

import argparse
import os
import json
import torch
import gc
from pathlib import Path
from tqdm import tqdm
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, AutoTokenizer


def compute_svd_truncated(
    weight: torch.Tensor, rank: int, out_dtype: torch.dtype = torch.bfloat16
) -> tuple:
    """
    Decompose weight matrix W (out_features x in_features) into:
        W ≈ U_r @ diag(S_r) @ V_r^T = A @ B
    where:
        A = U_r @ diag(S_r)  (out_features x rank)
        B = V_r^T             (rank x in_features)
    SVD is computed in float32 for numerical stability, then cast to `out_dtype`.
    """
    w = weight.float()
    U, S, Vh = torch.linalg.svd(w, full_matrices=False)
    U_r = U[:, :rank]
    S_r = S[:rank]
    Vh_r = Vh[:rank, :]
    A = U_r * S_r.unsqueeze(0)
    B = Vh_r
    error = (torch.norm(w - A @ B) / torch.norm(w)).item()
    return A.to(out_dtype).contiguous(), B.to(out_dtype).contiguous(), error


def get_rank(shape: tuple, rank_ratio: float, min_rank: int) -> int:
    out_features, in_features = shape
    max_rank = min(out_features, in_features)
    return min(max(min_rank, int(max_rank * rank_ratio)), max_rank)


def dequantize_fp8_blockwise(w_fp8: torch.Tensor, scale_inv: torch.Tensor) -> torch.Tensor:
    """
    Dequantize block-wise FP8 weights as used by Qwen/DeepSeek FP8 models.

    Args:
        w_fp8:     (out, in) tensor with dtype float8_e4m3fn
        scale_inv: (out//bs, in//bs) per-block scale, in bf16/fp32

    Returns:
        Dequantized weight as float32: w_fp8.float() * upsampled(scale_inv)
    """
    out_f, in_f = w_fp8.shape
    s_out, s_in = scale_inv.shape
    bs_out = out_f // s_out
    bs_in = in_f // s_in
    assert s_out * bs_out == out_f and s_in * bs_in == in_f, (
        f"FP8 shape mismatch: w={w_fp8.shape}, scale={scale_inv.shape}"
    )
    # Repeat each scale block over its bs_out x bs_in tile.
    scale_full = scale_inv.float().repeat_interleave(bs_out, dim=0).repeat_interleave(bs_in, dim=1)
    return w_fp8.float() * scale_full


def main():
    parser = argparse.ArgumentParser(description="SVD compression for transformer models")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--output_path", type=str, required=True)
    parser.add_argument("--rank_ratio", type=float, default=0.25,
                        help="Fraction of singular values to keep (0.0-1.0)")
    parser.add_argument("--min_rank", type=int, default=64)
    parser.add_argument("--target_modules", nargs="+",
                        default=["q_proj", "k_proj", "v_proj", "o_proj",
                                 "gate_proj", "up_proj", "down_proj"])
    parser.add_argument("--skip_layers", nargs="*", default=[],
                        help="Layer indices to skip (e.g. 0 1 62 63)")
    parser.add_argument("--device", type=str, default="cpu",
                        help="Device for SVD computation. 'cpu' is safest for VRAM.")
    parser.add_argument("--out_dtype", type=str, default="bfloat16",
                        choices=["bfloat16", "float16", "float32"],
                        help="Output dtype for SVD factors and dequantized weights")
    args = parser.parse_args()

    out_dtype = {"bfloat16": torch.bfloat16,
                 "float16": torch.float16,
                 "float32": torch.float32}[args.out_dtype]

    print(f"\n{'='*60}")
    print(f"SVD Compression")
    print(f"  Model:          {args.model_path}")
    print(f"  Output:         {args.output_path}")
    print(f"  Rank ratio:     {args.rank_ratio}")
    print(f"  Min rank:       {args.min_rank}")
    print(f"  Target modules: {args.target_modules}")
    print(f"  Skip layers:    {args.skip_layers}")
    print(f"  Device:         {args.device}")
    print(f"{'='*60}\n")

    skip_layers = set(int(x) for x in args.skip_layers)

    config = AutoConfig.from_pretrained(args.model_path, trust_remote_code=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)

    os.makedirs(args.output_path, exist_ok=True)
    tokenizer.save_pretrained(args.output_path)
    config.save_pretrained(args.output_path)

    model_path = Path(args.model_path)
    shard_files = sorted(model_path.glob("model*.safetensors"))
    if not shard_files:
        shard_files = sorted(model_path.glob("*.safetensors"))

    print(f"Found {len(shard_files)} shard file(s)\n")

    total_orig = 0
    total_comp = 0
    log_entries = []

    for shard_file in shard_files:
        print(f"Processing: {shard_file.name}")
        weights = load_file(str(shard_file), device="cpu")
        new_weights = {}

        # Identify FP8 weights with paired block scales: skip the scale tensors
        # (we'll consume them when dequantizing the corresponding .weight) and
        # dequantize+SVD-decompose the .weight in float32.
        scale_keys = {k for k in weights if k.endswith(".weight_scale_inv")}
        fp8_targets = {k[: -len(".weight_scale_inv")] + ".weight" for k in scale_keys}

        for name, weight in tqdm(weights.items(), desc=f"  {shard_file.name}", leave=False):
            if name in scale_keys:
                # Block scales are absorbed into the dequantized weight; drop them
                # from the output (the recombined SVD weight is no longer FP8).
                continue

            total_orig += weight.numel()

            # FP8 weight: dequantize first into a real float matrix.
            if name in fp8_targets:
                scale = weights[name[: -len(".weight")] + ".weight_scale_inv"]
                weight = dequantize_fp8_blockwise(weight, scale)

            # Determine if this weight should be decomposed
            is_target = (
                weight.dim() == 2
                and any(t in name for t in args.target_modules)
            )

            # Extract layer index from name like "...layers.12.self_attn.q_proj.weight"
            if is_target and skip_layers:
                parts = name.split(".")
                layer_idx = None
                for i, p in enumerate(parts):
                    if p == "layers" and i + 1 < len(parts):
                        try:
                            layer_idx = int(parts[i + 1])
                        except ValueError:
                            pass
                if layer_idx is not None and layer_idx in skip_layers:
                    is_target = False

            if is_target:
                rank = get_rank(weight.shape, args.rank_ratio, args.min_rank)
                w = weight.to(args.device)
                A, B, error = compute_svd_truncated(w, rank, out_dtype=out_dtype)
                del w

                base = name.removesuffix(".weight")
                new_weights[f"{base}.svd_A.weight"] = A.cpu()
                new_weights[f"{base}.svd_B.weight"] = B.cpu()

                comp_params = A.numel() + B.numel()
                total_comp += comp_params

                log_entries.append({
                    "layer": name,
                    "original_shape": list(weight.shape),
                    "rank": rank,
                    "A_shape": list(A.shape),
                    "B_shape": list(B.shape),
                    "relative_error": round(error, 6),
                    "param_reduction_pct": round((1 - comp_params / weight.numel()) * 100, 1),
                })

                if error > 0.1:
                    print(f"  WARNING: high error {error:.4f} in {name}")

                del A, B
            else:
                # If this came from FP8 dequantization, cast to out_dtype to
                # avoid storing a 4x-bloated fp32 tensor.
                if weight.dtype == torch.float32 and name in fp8_targets:
                    weight = weight.to(out_dtype)
                new_weights[name] = weight.contiguous()
                total_comp += weight.numel()

            gc.collect()

        out_shard = Path(args.output_path) / shard_file.name
        save_file(new_weights, str(out_shard))
        print(f"  Saved → {out_shard.name}")

        del weights, new_weights
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    ratio = total_orig / total_comp if total_comp else 0
    reduction = (1 - total_comp / total_orig) * 100 if total_orig else 0

    print(f"\n{'='*60}")
    print(f"COMPRESSION SUMMARY")
    print(f"  Original params:   {total_orig:,}")
    print(f"  Compressed params: {total_comp:,}")
    print(f"  Compression ratio: {ratio:.2f}x")
    print(f"  Param reduction:   {reduction:.1f}%")
    print(f"{'='*60}\n")

    log = {
        "config": {
            "rank_ratio": args.rank_ratio,
            "min_rank": args.min_rank,
            "target_modules": args.target_modules,
            "skip_layers": sorted(skip_layers),
        },
        "stats": {
            "original_params": total_orig,
            "compressed_params": total_comp,
            "compression_ratio": f"{ratio:.2f}x",
            "parameter_reduction": f"{reduction:.1f}%",
        },
        "layers": log_entries,
    }
    log_path = Path(args.output_path) / "svd_decomposition_log.json"
    with open(log_path, "w") as f:
        json.dump(log, f, indent=2)
    print(f"Log saved → {log_path}")


if __name__ == "__main__":
    main()
