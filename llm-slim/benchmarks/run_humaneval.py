#!/usr/bin/env python3
"""Run greedy HumanEval pass@1 for a local HuggingFace causal LM.

The script writes:
  - <name>_samples.jsonl: raw HumanEval completions
  - <name>_samples.jsonl_results.jsonl: official per-task correctness results
  - <name>_summary.json: aggregate benchmark metadata and pass@1
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
from human_eval.data import read_problems, write_jsonl
from human_eval.evaluation import evaluate_functional_correctness
from transformers import StoppingCriteria, StoppingCriteriaList
from tqdm import tqdm


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from llm_slim.model_utils import DTYPE_MAP, load_model_and_tokenizer, read_prompts  # noqa: E402
from llm_slim.phases import head_pruning, layer_removal  # noqa: E402


STOP_MARKERS = (
    "\nclass ",
    "\ndef ",
    "\nif __name__",
    "\nprint(",
    "\n# Task",
    "\n```",
    "\n\n\n",
    "\n# Here's",
    "\n# Here is",
    "\n# This code",
    "\n# Given ",
    "\n# write your code here",
    "\n# YOUR CODE HERE",
    "\n# -*-",
    "\n#--------------------------------",
    "\n<think>",
)


class StopOnSubstrings(StoppingCriteria):
    def __init__(self, tokenizer, prompt_len: int, markers: tuple[str, ...]):
        self.tokenizer = tokenizer
        self.prompt_len = prompt_len
        self.markers = markers

    def __call__(
        self,
        input_ids: torch.LongTensor,
        scores: torch.FloatTensor | None,
        **kwargs,
    ) -> bool:
        generated = input_ids[0, self.prompt_len:]
        # HumanEval completions are short; decoding the tail each step is cheaper
        # than letting generation continue after a complete function body.
        text = self.tokenizer.decode(generated[-96:], skip_special_tokens=True)
        return any(marker in text for marker in self.markers)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--dtype", default="bfloat16", choices=sorted(DTYPE_MAP))
    p.add_argument("--load-in-4bit", action="store_true")
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--timeout", type=float, default=3.0)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--trust-remote-code", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--slim-prompts", default=None,
                   help="If set, recreate the slimmed model in memory before benchmarking.")
    p.add_argument("--test-tail-prompts", type=int, default=4)
    p.add_argument("--layer-removal-ratio", type=float, default=0.10)
    p.add_argument("--layer-bi-score-ratio", type=float, default=0.35)
    p.add_argument("--head-removal-ratio", type=float, default=0.15)
    p.add_argument("--head-importance-score-ratio", type=float, default=0.35)
    return p.parse_args()


def trim_completion(text: str) -> str:
    """Keep only the likely function body completion for HumanEval."""
    # Some instruction/code models continue with explanation or dataset
    # boilerplate after the function body. HumanEval expects only the
    # completion appended to the prompt, so trim that continuation away.
    cut = len(text)
    for marker in STOP_MARKERS:
        idx = text.find(marker)
        if idx != -1:
            cut = min(cut, idx)
    text = text[:cut]

    inline_markers = (
        "# Here's",
        "# Here is",
        "# This code",
        "# Given ",
        "# write your code here",
        "# YOUR CODE HERE",
        "# -*-",
        "#--------------------------------",
        "```",
        "<think>",
    )
    cut = len(text)
    for marker in inline_markers:
        idx = text.find(marker)
        if idx != -1:
            cut = min(cut, idx)
    text = text[:cut]

    # Once generation has returned to column zero, it has almost certainly
    # left the requested function body and started a new top-level artifact.
    kept: list[str] = []
    for line in text.splitlines():
        if kept and line.strip() and not line.startswith((" ", "\t")):
            break
        kept.append(line)

    return "\n".join(kept).rstrip() + "\n"


@torch.inference_mode()
def generate_completion(model, tokenizer, prompt: str, max_new_tokens: int) -> tuple[str, str]:
    inputs = tokenizer(prompt, return_tensors="pt")
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}
    output = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        temperature=None,
        top_p=None,
        pad_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        use_cache=True,
        stopping_criteria=StoppingCriteriaList([
            StopOnSubstrings(tokenizer, inputs["input_ids"].shape[-1], STOP_MARKERS)
        ]),
    )
    generated_ids = output[0, inputs["input_ids"].shape[-1]:]
    raw = tokenizer.decode(generated_ids, skip_special_tokens=True)
    return trim_completion(raw), raw


def main() -> int:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    samples_path = out_dir / f"{args.name}_samples.jsonl"
    raw_path = out_dir / f"{args.name}_raw_generations.jsonl"
    summary_path = out_dir / f"{args.name}_summary.json"

    problems = read_problems()
    items = list(problems.items())
    if args.limit is not None:
        items = items[: args.limit]

    started = time.time()
    print(
        f"Loading {args.model} ({args.dtype}, device={args.device}"
        f"{', 4bit' if args.load_in_4bit else ''})..."
    )
    model, tokenizer = load_model_and_tokenizer(
        args.model,
        dtype=DTYPE_MAP[args.dtype],
        device=args.device,
        trust_remote_code=args.trust_remote_code,
        load_in_4bit=args.load_in_4bit,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    slim_phase_results = []
    if args.slim_prompts:
        prompts = read_prompts(args.slim_prompts)
        n_test = max(0, min(args.test_tail_prompts, len(prompts)))
        slimming_prompts = prompts[:-n_test] if n_test else prompts
        if not slimming_prompts:
            raise SystemExit("No prompts left for slimming.")
        print(
            f"Recreating slim model in memory with {len(slimming_prompts)} slimming prompts "
            f"and {n_test} held-out prompts."
        )
        slim_phase_results.append(
            layer_removal.run_phase(
                model,
                tokenizer,
                slimming_prompts,
                ratio=args.layer_removal_ratio,
                bi_score_ratio=args.layer_bi_score_ratio,
            )
        )
        slim_phase_results.append(
            head_pruning.run_phase(
                model,
                tokenizer,
                slimming_prompts,
                ratio=args.head_removal_ratio,
                importance_score_ratio=args.head_importance_score_ratio,
            )
        )

    generation_started = time.time()
    samples = []
    raw_generations = []
    for task_id, problem in tqdm(items, desc=f"Generating {args.name}"):
        completion, raw = generate_completion(
            model, tokenizer, problem["prompt"], args.max_new_tokens
        )
        samples.append({"task_id": task_id, "completion": completion})
        raw_generations.append({"task_id": task_id, "raw_generation": raw})

    write_jsonl(str(samples_path), samples)
    write_jsonl(str(raw_path), raw_generations)

    elapsed_generation_s = time.time() - generation_started
    print(f"Evaluating {samples_path}...")
    pass_at = evaluate_functional_correctness(
        str(samples_path),
        k=[1],
        n_workers=4,
        timeout=args.timeout,
        ignore_incomplete=args.limit is not None,
    )

    result_path = Path(str(samples_path) + "_results.jsonl")
    passed = 0
    total = 0
    failures: dict[str, int] = {}
    with result_path.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            total += 1
            passed += int(bool(row.get("passed")))
            result = str(row.get("result", "unknown"))
            if not row.get("passed"):
                failures[result.split(":", 1)[0]] = failures.get(result.split(":", 1)[0], 0) + 1

    summary = {
        "name": args.name,
        "model": args.model,
        "samples": total,
        "passed": passed,
        "failed": total - passed,
        "pass_at_1": pass_at.get("pass@1"),
        "max_new_tokens": args.max_new_tokens,
        "timeout_s": args.timeout,
        "dtype": args.dtype,
        "device": args.device,
        "load_in_4bit": args.load_in_4bit,
        "seed": args.seed,
        "slim_prompts": args.slim_prompts,
        "slim_phase_results": slim_phase_results,
        "elapsed_generation_s": elapsed_generation_s,
        "elapsed_setup_s": generation_started - started,
        "elapsed_total_s": time.time() - started,
        "failure_kinds": failures,
        "samples_file": str(samples_path),
        "results_file": str(result_path),
        "raw_generations_file": str(raw_path),
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
