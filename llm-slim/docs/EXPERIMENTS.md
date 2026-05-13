# Experiment Findings

This note records the Qwen3.6-27B compression and HumanEval checks performed on
2026-05-14. Paths in commands are examples from the local machine; replace them
with your own model and llama.cpp locations.

## Hardware

- GPU: RTX 3090, 24 GB VRAM
- Large-model load path: bitsandbytes NF4 4-bit with BF16 compute
- GGUF validation: llama.cpp server smoke test

## Compression Run

Source model:

```text
/root/models/Qwen3.6-27B
```

Prompt file:

```text
prompts/example_prompts.txt
```

Settings:

```bash
llm-slim \
  --model /root/models/Qwen3.6-27B \
  --prompts prompts/example_prompts.txt \
  --output runs/qwen36-27b-scorebudget-heldout \
  --phases layer_removal,head_pruning \
  --layer-removal-ratio 0.10 \
  --layer-bi-score-ratio 0.35 \
  --head-removal-ratio 0.15 \
  --head-importance-score-ratio 0.35 \
  --test-tail-prompts 4 \
  --dtype bfloat16 \
  --load-in-4bit \
  --n-samples 4 \
  --max-new-tokens 60 \
  --skip-perplexity
```

Result:

- prompt count: 193 total
- slimming prompts: 189
- held-out prompts: 4
- layers before: 64
- layers after: 56
- removed layers: `[11, 12, 13, 14, 15, 16, 17, 18]`
- KV groups pruned: 9
- held-out mean ROUGE-L: `0.6352547874`
- held-out min ROUGE-L: `0.5538461538`
- held-out warnings below 0.5 ROUGE-L: 0

Interpretation: the compression looked acceptable against the small held-out
prompt set, but that validation was not enough to predict code benchmark quality.

## GGUF Export and llama.cpp Smoke Test

Export command:

```bash
llm-slim-gguf \
  --model_path runs/qwen36-27b-scorebudget-heldout \
  --output runs/qwen36-27b-scorebudget-heldout.Q4_K_M.gguf \
  --quant Q4_K_M \
  --llama-cpp-dir /root/.unsloth/llama.cpp
```

Result:

- final GGUF size: about 13.70 GiB
- llama.cpp loaded the model successfully
- a completion request returned HTTP 200 with a plausible response
- local llama.cpp build was CPU-only during the smoke test, so this validated
  loadability rather than GPU throughput

## HumanEval Method

Benchmark script:

```text
benchmarks/run_humaneval.py
```

Important settings:

- benchmark: HumanEval
- samples per task: 1
- decoding: greedy
- max new tokens: 512
- execution timeout: 10 seconds
- dtype: BF16 compute
- loading: bitsandbytes NF4 4-bit
- seed: 0
- completion trimming: enabled before official HumanEval evaluation

The saved slim bnb checkpoint could not be directly reloaded for generation due
to a bitsandbytes quant-state assertion. For HumanEval, the script therefore
loads the base model and recreates the same slim structure in memory before
generation.

Base command:

```bash
python benchmarks/run_humaneval.py \
  --model /root/models/Qwen3.6-27B \
  --name base_qwen36_27b_rerun512 \
  --out-dir runs/humaneval-qwen36-27b-scorebudget-rerun-512 \
  --device auto \
  --dtype bfloat16 \
  --load-in-4bit \
  --max-new-tokens 512 \
  --timeout 10 \
  --seed 0
```

Slim command:

```bash
python benchmarks/run_humaneval.py \
  --model /root/models/Qwen3.6-27B \
  --name slim_qwen36_27b_scorebudget_heldout_rerun512 \
  --out-dir runs/humaneval-qwen36-27b-scorebudget-rerun-512 \
  --device auto \
  --dtype bfloat16 \
  --load-in-4bit \
  --max-new-tokens 512 \
  --timeout 10 \
  --seed 0 \
  --slim-prompts prompts/example_prompts.txt \
  --test-tail-prompts 4 \
  --layer-removal-ratio 0.10 \
  --layer-bi-score-ratio 0.35 \
  --head-removal-ratio 0.15 \
  --head-importance-score-ratio 0.35
```

## HumanEval Results

| Model | Passed | Failed | pass@1 | Generation time |
| --- | ---: | ---: | ---: | ---: |
| Base Qwen3.6-27B | 128 / 164 | 36 | 78.05% | 2619.0s |
| Slim score-budget | 82 / 164 | 82 | 50.00% | 1202.7s |

Delta:

- pass@1 changed by `-28.05` percentage points
- relative pass@1 changed by `-35.94%`
- slim generation was `54.08%` faster in this runner
- 79 tasks passed on both models
- 33 tasks failed on both models
- 49 tasks passed on base but failed on slim
- 3 tasks failed on base but passed on slim

## Evaluation

The HumanEval regression appears real for this recipe. Increasing the generation
cap from 256 to 512 tokens and increasing the execution timeout from 3 to 10
seconds did not recover the slim model's score.

The most likely cause is the compression setting itself: removing eight middle
layers plus pruning nine KV groups is too aggressive for code synthesis. The
prompt file used for slimming is software-engineering flavored, but it is not a
HumanEval-style code-completion calibration set.

## Possible Paths For Next Experiments

1. Run layer-only compression at lower ratios such as 0.03 and 0.05.
2. Run head-only pruning at lower ratios.
3. Compare layer-only vs head-only before combining them.
4. Add code-completion prompts to the slimming set if HumanEval retention is a
   goal.
5. Evaluate held-out prompts with task-level metrics, not only ROUGE-L against
   base generations.

The main finding worth sharing: prompt-targeted post-training compression can
produce a valid, faster, llama.cpp-loadable model, but preserving broad coding
ability requires a stricter benchmark-driven quality budget than the first
score-budget recipe used here.
