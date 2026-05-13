# llm-slim

Use-case-targeted post-training compression for HuggingFace causal language
models.

`llm-slim` takes a model and a plain text prompt list, measures which parts of
the model matter least for those prompts, and saves a smaller or sparser model.
It does not require labels, gradients, or fine-tuning data.

## What It Does

The CLI can run three compression phases, independently or together:

- **Layer removal:** scores decoder blocks by Block Influence, then removes the
  least influential blocks while protecting the first and last layers.
- **Head pruning:** scores attention output magnitude, then zeroes low-importance
  GQA KV groups without changing tensor shapes.
- **LASER:** applies layer-selective SVD reconstruction to reduce effective rank,
  optionally replacing weights with factorized low-rank modules.

For hybrid Qwen3.5/Qwen3.6-style models, the layer-removal path preserves full
attention periods and updates config metadata needed by GGUF conversion.

## Install

```bash
cd llm-slim
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e .
```

Optional extras:

```bash
pip install bitsandbytes human-eval
```

`bitsandbytes` is needed for `--load-in-4bit`. `human-eval` is only needed for
the benchmark runner.

## Quick Start

```bash
llm-slim \
  --model /path/to/model \
  --prompts prompts/example_prompts.txt \
  --output runs/my-slim-model \
  --phases layer_removal,head_pruning \
  --layer-removal-ratio 0.10 \
  --layer-bi-score-ratio 0.35 \
  --head-removal-ratio 0.15 \
  --head-importance-score-ratio 0.35 \
  --test-tail-prompts 4 \
  --dtype bfloat16 \
  --load-in-4bit \
  --skip-perplexity
```

The last `--test-tail-prompts` prompts are held out from compression scoring and
used only for validation.

## Score Budgets

Fixed removal ratios are useful, but they can be too blunt. `llm-slim` also has
score-budget controls:

- `--layer-removal-ratio`: maximum fraction of layers to remove
- `--layer-bi-score-ratio`: normalized BI score budget for deciding whether the
  next layer is still weak enough to remove
- `--head-removal-ratio`: maximum fraction of attention heads to prune
- `--head-importance-score-ratio`: normalized importance score budget for head
  pruning

`1.0` keeps the old bottom-N behavior. Smaller values allow the run to stop
early when the next candidates look less confidently removable.

## GGUF Export

For bnb-4bit saved models, llama.cpp needs normal floating-point tensors before
quantization. The helper CLI dequantizes to temporary BF16/F16 safetensors,
converts with llama.cpp, then quantizes:

```bash
llm-slim-gguf \
  --model_path runs/my-slim-model \
  --output runs/my-slim-model.Q4_K_M.gguf \
  --quant Q4_K_M \
  --llama-cpp-dir /path/to/llama.cpp
```

## HumanEval Benchmark

The benchmark harness is in [`benchmarks/run_humaneval.py`](benchmarks/run_humaneval.py).
It uses greedy generation, trims common explanation/boilerplate continuations,
then calls the official HumanEval evaluator.

Base model:

```bash
python benchmarks/run_humaneval.py \
  --model /path/to/Qwen3.6-27B \
  --name base \
  --out-dir runs/humaneval \
  --dtype bfloat16 \
  --load-in-4bit \
  --max-new-tokens 512 \
  --timeout 10
```

Recreate and benchmark a slim model in memory:

```bash
python benchmarks/run_humaneval.py \
  --model /path/to/Qwen3.6-27B \
  --name slim \
  --out-dir runs/humaneval \
  --dtype bfloat16 \
  --load-in-4bit \
  --max-new-tokens 512 \
  --timeout 10 \
  --slim-prompts prompts/example_prompts.txt \
  --test-tail-prompts 4 \
  --layer-removal-ratio 0.10 \
  --layer-bi-score-ratio 0.35 \
  --head-removal-ratio 0.15 \
  --head-importance-score-ratio 0.35
```

The in-memory path avoids a current limitation where reloading a saved bnb-4bit
slim checkpoint can fail inside bitsandbytes quant-state initialization.

## Findings So Far

On Qwen3.6-27B with the score-budget recipe above:

- layers changed from 64 to 56
- removed layers were 11 through 18
- 9 KV groups were pruned
- held-out prompt ROUGE-L validation passed without warnings
- GGUF export to `Q4_K_M` succeeded and loaded in llama.cpp
- HumanEval base pass@1: 128 / 164, 78.05%
- HumanEval slim pass@1: 82 / 164, 50.00%
- slim generation in the HumanEval harness was 54.08% faster

The conclusion is not "this compression method is ready for code models." The
current conclusion is sharper: prompt-set validation can look healthy while code
synthesis regresses badly. For code-preserving compression, the next experiments
should isolate layer removal and head pruning separately, then use lower removal
ratios and code-focused prompts.

More detail is in [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md). The longer
project log is in [`PROJECT.md`](PROJECT.md).

## Tests

The lightweight unit tests cover selector behavior and do not need a model:

```bash
python -m unittest discover -s tests
```

## Caveats

- The project is experimental research code, not a production compression
  library.
- Physical head removal is intentionally gated; the default pruning path zeroes
  weights while preserving model shapes.
- LASER without `--laser-factorize` changes effective rank but not parameter
  count.
- Large model runs depend heavily on local GPU memory, CUDA, transformers,
  bitsandbytes, and llama.cpp versions.

## License

MIT. See [`../LICENSE`](../LICENSE).
