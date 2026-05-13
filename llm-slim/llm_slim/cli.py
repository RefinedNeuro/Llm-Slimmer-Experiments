"""Command-line entry point for llm-slim."""

from __future__ import annotations

import argparse
import gc
import random
import sys

import torch

from .model_utils import (
    DTYPE_MAP,
    load_model_and_tokenizer,
    num_params,
    read_prompts,
    save_model,
)
from .phases import layer_removal, head_pruning, laser
from .report import write_report
from .validation import (
    cache_reference_outputs,
    compare_against_reference,
    perplexity,
)


VALID_PHASES = {"layer_removal", "head_pruning", "laser"}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="llm-slim",
        description="Use-case-targeted post-training LLM compression.",
    )
    p.add_argument("--model", required=True, help="HuggingFace model name or local path")
    p.add_argument("--prompts", required=True, help="Path to prompts.txt (one prompt per line)")
    p.add_argument("--output", required=True, help="Output directory for compressed model")
    p.add_argument("--phases", default="layer_removal,head_pruning,laser",
                   help="Comma-separated phase list")
    p.add_argument("--layer-removal-ratio", type=float, default=0.25)
    p.add_argument("--layer-bi-score-ratio", type=float, default=1.0,
                   help="Score budget for layer removal. 1.0 keeps the old "
                        "bottom-N%% behavior; lower values only remove layers "
                        "inside the weakest normalized BI+std band.")
    p.add_argument("--head-removal-ratio", type=float, default=0.20)
    p.add_argument("--head-importance-score-ratio", type=float, default=1.0,
                   help="Score budget for head pruning. 1.0 keeps the old "
                        "bottom-N%% behavior; lower values only prune heads "
                        "inside the weakest normalized importance band.")
    p.add_argument("--laser-rank-fraction", type=float, default=0.85)
    p.add_argument("--laser-adaptive", action="store_true",
                   help="Use energy-threshold adaptive rank instead of fixed fraction")
    p.add_argument("--laser-energy-threshold", type=float, default=0.99)
    p.add_argument("--laser-factorize", action="store_true",
                   help="Replace SVD'd Linears with stacked low-rank pair (real param savings)")
    p.add_argument("--physical-head-removal", action="store_true",
                   help="Slice attention tensors instead of zeroing (not yet implemented)")
    p.add_argument("--device", default="auto",
                   help="auto, cuda, cpu, cuda:0, ...")
    p.add_argument("--dtype", default="float16", choices=list(DTYPE_MAP.keys()))
    p.add_argument("--load-in-4bit", action="store_true",
                   help="Load source model in bnb-4bit NF4 (needed for 27B+ on 24GB GPUs)")
    p.add_argument("--save-gguf", default=None, metavar="GGUF_PATH",
                   help="After saving the compressed HF model, also export a GGUF "
                        "to this path (default quant: Q4_K_M; configurable with "
                        "--gguf-quant)")
    p.add_argument("--gguf-quant", default="Q4_K_M",
                   help="Final GGUF quantization (Q4_K_M, Q5_K_M, Q8_0, BF16, F16, ...)")
    p.add_argument("--llama-cpp-dir", default="/root/.unsloth/llama.cpp",
                   help="Path to llama.cpp checkout for GGUF tooling")
    p.add_argument("--max-new-tokens", type=int, default=100,
                   help="Tokens to generate per prompt during validation")
    p.add_argument("--n-samples", type=int, default=10,
                   help="How many side-by-side samples to include in the report")
    p.add_argument("--test-tail-prompts", type=int, default=4,
                   help="Reserve this many prompts from the end of the prompt "
                        "file for validation/testing only, excluding them from "
                        "slimming scores.")
    p.add_argument("--validate", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--skip-perplexity", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--verbose", action="store_true")
    return p.parse_args(argv)


def _split_phases(s: str) -> list[str]:
    out = [x.strip() for x in s.split(",") if x.strip()]
    bad = [x for x in out if x not in VALID_PHASES]
    if bad:
        raise SystemExit(f"Unknown phases: {bad}. Valid: {sorted(VALID_PHASES)}")
    return out


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    phases = _split_phases(args.phases)
    prompts = read_prompts(args.prompts)
    if len(prompts) < 5:
        print(f"Warning: only {len(prompts)} prompts loaded — recommended ≥20.", file=sys.stderr)
    print(f"Loaded {len(prompts)} prompts.")

    n_test = max(0, min(args.test_tail_prompts, len(prompts)))
    if n_test:
        slimming_prompts = prompts[:-n_test]
        validation_prompts = prompts[-n_test:]
    else:
        slimming_prompts = prompts
        validation_prompts = prompts
    if not slimming_prompts:
        raise SystemExit(
            "No prompts left for slimming after reserving test-tail prompts; "
            "lower --test-tail-prompts or add more prompts."
        )
    print(
        f"Using {len(slimming_prompts)} slimming prompts and "
        f"{len(validation_prompts)} held-out test prompts."
    )

    dtype = DTYPE_MAP[args.dtype]
    print(f"Loading model {args.model} ({args.dtype}, device={args.device}"
          f"{', 4bit' if args.load_in_4bit else ''})...")
    model, tokenizer = load_model_and_tokenizer(
        args.model, dtype=dtype, device=args.device, load_in_4bit=args.load_in_4bit
    )
    print(f"Original parameters: {num_params(model):,}")

    # Sample subset for reference generation (full set would be slow for 100+ prompts).
    sample_idx = sorted(
        random.sample(
            range(len(validation_prompts)),
            k=min(args.n_samples, len(validation_prompts)),
        )
    )
    sample_prompts = [validation_prompts[i] for i in sample_idx]

    references: list[str] | None = None
    ppl_before: float | None = None
    if args.validate:
        print("Caching reference outputs (pre-compression)...")
        references = cache_reference_outputs(
            model, tokenizer, sample_prompts, max_new_tokens=args.max_new_tokens
        )
        if not args.skip_perplexity:
            print("Computing reference perplexity...")
            ppl_before = perplexity(model, tokenizer, sample_prompts)
            print(f"  Perplexity (before): {ppl_before:.3f}")

    phase_results: list[dict] = []

    if "layer_removal" in phases:
        print("\n=== Phase 1: Layer Removal ===")
        res = layer_removal.run_phase(
            model, tokenizer, slimming_prompts,
            ratio=args.layer_removal_ratio,
            bi_score_ratio=args.layer_bi_score_ratio,
            verbose=args.verbose,
        )
        phase_results.append(res)
        print(f"  Layers: {res['layers_before']} → {res['layers_after']}")
        print(f"  Removed indices: {res['removed_indices']}")
        print(f"  Param reduction: {res['param_reduction_pct']}%")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if "head_pruning" in phases:
        print("\n=== Phase 2: Head Pruning ===")
        res = head_pruning.run_phase(
            model, tokenizer, slimming_prompts,
            ratio=args.head_removal_ratio,
            importance_score_ratio=args.head_importance_score_ratio,
            physical=args.physical_head_removal,
            verbose=args.verbose,
        )
        phase_results.append(res)
        print(f"  KV groups pruned: {res['kv_groups_pruned']}")
        print(f"  Effective param reduction (nonzero): {res['effective_reduction_pct']}%")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if "laser" in phases:
        print("\n=== Phase 3: LASER ===")
        res = laser.run_phase(
            model,
            rank_fraction=args.laser_rank_fraction,
            adaptive=args.laser_adaptive,
            energy_threshold=args.laser_energy_threshold,
            factorize=args.laser_factorize,
            verbose=args.verbose,
        )
        phase_results.append(res)
        print(f"  Matrices touched: {res['matrices_processed']}")
        print(f"  Param reduction: {res['param_reduction_pct']}%")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"\nFinal parameters: {num_params(model):,}")

    validation_result = None
    ppl_after: float | None = None
    if args.validate and references is not None:
        print("\nValidating against reference outputs...")
        validation_result = compare_against_reference(
            model, tokenizer, sample_prompts, references,
            max_new_tokens=args.max_new_tokens,
        )
        print(f"  Mean ROUGE-L: {validation_result['mean_rouge_l']:.3f}")
        print(f"  Warnings (< 0.5): {validation_result['n_warnings']}")
        if not args.skip_perplexity:
            print("Computing post-compression perplexity...")
            ppl_after = perplexity(model, tokenizer, sample_prompts)
            print(f"  Perplexity (after): {ppl_after:.3f}")

    print(f"\nSaving compressed model to {args.output}...")
    save_model(model, tokenizer, args.output)

    samples = (
        validation_result["rows"][:args.n_samples] if validation_result else None
    )
    report_path = write_report(
        args.output,
        model_name=args.model,
        args={
            **vars(args),
            "slimming_prompt_count": len(slimming_prompts),
            "heldout_test_prompt_count": len(validation_prompts),
        },
        phase_results=phase_results,
        validation_result=validation_result,
        perplexity_before=ppl_before,
        perplexity_after=ppl_after,
        sample_pairs=samples,
    )
    print(f"Report → {report_path}")

    if args.save_gguf:
        # Free the in-memory model first so the GGUF export can reload cleanly.
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
        from .gguf_export import export_compressed_to_gguf
        print(f"\nExporting GGUF → {args.save_gguf} (quant={args.gguf_quant})")
        export_compressed_to_gguf(
            args.output,
            args.save_gguf,
            quant=args.gguf_quant,
            llama_cpp_dir=args.llama_cpp_dir,
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
