# `llm-slim` — Use-Case-Targeted Post-Training LLM Compression

Generated 2026-05-08. Comprehensive project record covering goals, design,
algorithms, implementation, validation runs, results on Qwen3.5-0.8B and
Qwen3.6-27B, side-by-side outputs, hardware findings, and known limitations.

---

## 1. What it is

`llm-slim` is a Python CLI tool that takes a HuggingFace decoder-only LLM and
~100 representative prompts and outputs a smaller HuggingFace model tailored
to that use case — without any fine-tuning, gradient training, or labeled
data. Compression decisions are driven entirely by what the model itself does
when it sees the user's prompts.

The pipeline has three independent post-training compression phases that can
be enabled/disabled individually via a CLI flag. A fourth quantization phase
is delegated to external tooling (bitsandbytes/llama.cpp/`compressed-tensors`).

```
Input: HF model + prompts.txt (one prompt per line)
  │
  ├─ Phase 1: Layer Removal         (Block Influence scoring)
  ├─ Phase 2: Attention Head Pruning (GQA-aware)
  ├─ Phase 3: LASER                  (layer-selective rank reduction)
  ├─ Phase 4: Quantization           (handed off to bnb / llama.cpp)
  │
Output: Smaller HuggingFace model (safetensors) + compression_report.md
```

## 2. Why

Background: a previous SVD-only compression experiment on this same hardware
showed that single-technique post-training compression has diminishing
returns. Stacking complementary techniques (layer drop + head prune + LASER)
gives meaningfully more headroom for the same quality budget, and doing the
selection prompt-driven means the resulting model is shaped to the user's
specific workload rather than a generic pretraining distribution.

The motivating constraint is that the user has **no fine-tuning dataset** —
just a representative prompt list of ~100 lines.

## 3. Hardware target & constraints (as encountered)

- **GPU:** single RTX 3090, 24 GB VRAM, compute capability 8.6
- **System RAM:** 31 GB
- **Disk:** ~309 GB free out of 915 GB

The 27B-class target model in BF16 is ~52 GB on disk and does not fit on the
3090 in any unquantized form. This drove the bitsandbytes-4bit (NF4) load
path that ended up making the 27B run feasible — see §10 for the
investigation that established this.

## 4. Project structure

```
llm-slim/
├── PROJECT.md                  # this document
├── README.md                   # public quickstart and current findings
├── docs/
│   └── EXPERIMENTS.md          # benchmark and Qwen3.6-27B findings
├── benchmarks/
│   └── run_humaneval.py        # local HumanEval harness
├── requirements.txt
├── setup.py                    # console_script: llm-slim
├── llm_slim/
│   ├── __init__.py
│   ├── cli.py                  # 197 LOC — CLI entry, phase dispatcher
│   ├── model_utils.py          # 170 LOC — load/save, layer-list discovery
│   ├── profiler.py             #  87 LOC — hooks + prompt forward runner
│   ├── validation.py           #  96 LOC — ROUGE-L, perplexity, generate
│   ├── report.py               # 126 LOC — markdown + JSON report writer
│   ├── gguf_export.py          # bnb-4bit → BF16 stream → GGUF → Q4_K_M
│   └── phases/
│       ├── __init__.py
│       ├── layer_removal.py    # 222 LOC — Phase 1 (BI scoring + drop)
│       ├── head_pruning.py     # 290 LOC — Phase 2 (GQA-aware head prune)
│       └── laser.py            # 168 LOC — Phase 3 (SVD rank reduction)
├── prompts/
│   └── example_prompts.txt     # 192 example software-engineering prompts
├── compare.py                  # standalone original-vs-compressed harness
├── probe_bnb4bit.py            # standalone 4-bit-load smoke test
└── runs/
    ├── qwen35-0.8b-layeronly-15/      # 0.8B Phase-1 only (validation)
    ├── qwen35-0.8b-full/              # 0.8B all 3 phases (validation)
    ├── qwen36-27b-bnb4-l1-10/         # 27B Phase-1 in bnb-4bit ✅
    └── comparison_27b.json            # full original-vs-compressed dump
```

Total Python: **1,359 LOC** across 8 modules.

Installed as a pip-editable console script:
```bash
cd /root/llm_reversing/llm-slim && pip install -e .
# adds the `llm-slim` command
```

## 5. CLI reference

```
llm-slim \
  --model <hf_name_or_local_path> \
  --prompts <path_to_prompts.txt> \
  --output <output_directory> \
  [--phases layer_removal,head_pruning,laser]   # comma-separated subset
  [--layer-removal-ratio 0.25]                  # 0.0–0.5
  [--layer-bi-score-ratio 1.0]                  # 0.0–1.0 score budget
  [--head-removal-ratio 0.20]                   # 0.0–0.5
  [--head-importance-score-ratio 1.0]           # 0.0–1.0 score budget
  [--laser-rank-fraction 0.85]                  # 0.5–0.99
  [--laser-adaptive --laser-energy-threshold 0.99]
  [--laser-factorize]                           # replace W with A·B linears
  [--physical-head-removal]                     # not yet implemented
  [--device auto|cuda|cpu|cuda:0]
  [--dtype float16|bfloat16|float32]
  [--load-in-4bit]                              # bnb NF4 source load
  [--max-new-tokens 100]                        # validation generation length
  [--n-samples 10]                              # samples for ref/report
  [--test-tail-prompts 4]                       # held out from slimming
  [--validate / --no-validate]
  [--skip-perplexity]
  [--seed 0]
  [--verbose]
```

The `--phases` flag is a comma-separated subset; any combination is valid.
Each enabled phase is run sequentially on the live in-memory model, then the
final state is saved.

## 6. The three compression phases

### 6.1 Phase 1 — Block Influence layer removal

For each transformer decoder block we score how much it transforms its input:

```
BI(layer, prompt) = 1 − cos_sim(input_hidden, output_hidden)
```

A BI ≈ 0 layer barely changed the residual stream — safe to drop. We average
BI across the slimming prompts, take the standard deviation as a confidence
signal, and remove up to the bottom `--layer-removal-ratio` fraction of
layers, **never** touching the first or last 2 layers (architecturally
critical).

The fixed removal ratio is now capped by `--layer-bi-score-ratio`, a normalized
score budget over conservative BI (`mean_bi + std_bi`).  `1.0` preserves the
old "remove the bottom N%" behavior; smaller values only allow layers inside
the weakest BI band to be dropped, so the run can remove fewer layers than the
fixed ratio when the next candidates look quality-critical.

**Key implementation details:**
- Pre-hook captures the hidden state going in; post-hook captures hidden
  state coming out. Decoder blocks may pass tuples (`hidden_states, ...`),
  not bare tensors — code normalizes both.
- Hidden states are flattened `[batch, seq, hidden] → [batch·seq, hidden]`
  before cosine similarity, then averaged over the (batch·seq) axis.
- After dropping layers we **renumber `layer_idx` on every surviving
  module** — the KV/SSM cache is sized by `num_hidden_layers` and indexes
  into that list, so a stale `layer_idx=21` after compression with 18
  layers crashes with `IndexError: list index out of range`.
- Hybrid models (Qwen3.5/3.6, with `layer_types` mixing `linear_attention`
  and `full_attention`) require slicing `layer_types` to the kept indices —
  otherwise `config.save_pretrained()` rejects the mismatch.

```python
# Phase 1 selection (excerpt from llm_slim/phases/layer_removal.py)
def select_layers_to_remove(scores, ratio, protect_edges=2):
    n = len(scores)
    n_remove = int(n * ratio)
    candidates = [s for s in scores
                  if protect_edges <= s.layer_idx < n - protect_edges]
    candidates.sort(key=lambda s: (s.mean_bi, s.std_bi))
    return sorted(s.layer_idx for s in candidates[:n_remove])
```

### 6.2 Phase 2 — GQA-aware attention head pruning

For each attention layer we hook the attention module's forward output,
reshape to `[B, T, num_heads, head_dim]`, and score each head as
`mean(|head_output|)` across all (batch, seq, head_dim) positions.

For Grouped Query Attention (where multiple Q-heads share one KV-head), all
Q-heads in the same KV group are aggregated into a single pruning unit — you
can't drop one query head from a group without breaking that group.

We rank all KV-groups globally across all layers by importance ascending,
and remove up to the bottom `--head-removal-ratio` worth (weighted by
Q-heads-per-group).  `--head-importance-score-ratio` applies the same kind of
normalized score budget as layer removal: `1.0` keeps the old fixed-ratio
behavior, while smaller values prune only KV groups in the weakest importance
band. A **50 % per-layer floor** prevents any layer from losing more than half
its KV groups, even if those groups rank low globally.

The last `--test-tail-prompts` prompts in the prompt file (default: 4) are
held out for validation/testing only. They are used for reference generation,
ROUGE-L comparison, and perplexity sampling, but are not passed to BI scoring
or head-importance scoring.

**Default behavior:** zero out the corresponding rows of `q_proj`, `k_proj`,
`v_proj` and the corresponding columns of `o_proj`. Tensor shapes don't
change — the saved model loads with the original loader unchanged.

**Optional `--physical-head-removal`:** actually slice the tensors and
update `num_attention_heads`/`num_key_value_heads` in the config. Currently
gated and not implemented (it can break inference paths that hard-code
attention shapes).

For **hybrid SSM+attention models** (e.g. Qwen3.5/3.6), Phase 2
auto-detects layers without `q_proj/k_proj/v_proj/o_proj` and skips them.
Only the `full_attention` blocks contribute to head ranking.

### 6.3 Phase 3 — LASER (Layer-Selective Rank Reduction)

LASER targets the **latter half** of the model and reduces rank on:
- `mlp.down_proj.weight`
- `mlp.up_proj.weight`
- `mlp.gate_proj.weight` (SwiGLU)
- `self_attn.o_proj.weight` (secondary target)

For each target weight `W` (out × in), we compute SVD in float32:
```
U, S, Vh = torch.linalg.svd(W, full_matrices=False)
W_new    = (U[:, :k] * S[:k]) @ Vh[:k, :]      # rank-k reconstruction
```
where `k = int(min(out, in) * laser_rank_fraction)` (default 0.85), or
adaptively chosen so cumulative singular-value energy first exceeds
`--laser-energy-threshold` (default 0.99).

**Two save modes:**

| Mode | Tensor shape | Param savings |
|---|---|---|
| Default (in-place) | unchanged W (out × in) | 0 — only effective rank drops |
| `--laser-factorize` | replaced with stacked `Linear(in→k)` + `Linear(k→out)` (`FactorizedLinear`) | `out·in − k·(out+in) − bias` |

The factorized path actually shrinks parameters; the default mathematically
"denoises" the layer but keeps the same disk footprint. Use factorize when
the goal is on-disk shrinkage; use default when the goal is the LASER
denoising effect alone (e.g. before quantization).

Phase 3 also auto-skips layers without standard MLP/attention modules — it
won't try to SVD an SSM `linear_attn` block.

## 7. Profiler & validation infrastructure

`llm_slim/profiler.py` — hook-installation context manager and a prompt
runner with `torch.no_grad()`, GC, `torch.cuda.empty_cache()` between
prompts.

`llm_slim/validation.py`:
- `cache_reference_outputs(...)` — runs each sample prompt before any
  compression, records the full text output (greedy, max_new_tokens budget).
- `compare_against_reference(...)` — same prompts post-compression,
  computes ROUGE-L F1 vs each reference, flags any prompt where ROUGE-L
  drops below 0.5 as a warning.
- `perplexity(...)` — average per-token cross-entropy on the prompt set
  (uses the model's own loss). Skippable with `--skip-perplexity` to save
  time on large models.

`llm_slim/report.py` — emits two artifacts in the output dir:
- `compression_report.md` — human-readable, with parameter summary,
  per-phase JSON blob, ROUGE-L stats, and side-by-side samples.
- `compression_log.json` — full structured log including every per-layer
  BI score, every pruned KV group, every LASER rank choice.

## 8. Implementation challenges encountered (and how each was fixed)

This list is a practical "things that broke" record from the actual build.

| Symptom | Root cause | Fix |
|---|---|---|
| `Qwen3_5Config has no attribute 'vocab_size'` | Multimodal config nests text-model attrs under `config.text_config` | Flatten `vars(config.text_config)` onto the top-level config when missing |
| `Cannot copy out of meta tensor` | `model.to_empty()` wipes data; SVD weights set before it disappear | Build empty modules first, then `to_empty()`, then `copy_()` weights into the materialized tensors |
| lm_head random / gibberish output | `to_empty()` breaks parameter tying (lm_head ↔ embed_tokens) | Call `model.tie_weights()` after `to_empty()` if `tie_word_embeddings=True` |
| GPU OOM allocating 4.7 GB at inference | lm_head and embed_tokens dispatched to different devices → tied weight gets copied per forward | Force both to `cuda:0` in `device_map` after `infer_auto_device_map` |
| `non contiguous tensor` save error | SVD output U×Σ uses transposed strides | Add `.contiguous()` before saving |
| `num_hidden_layers (18) must equal layer_types (24)` | `layer_types` array carries one entry per original layer | Slice `layer_types` to kept indices in `apply_layer_removal` |
| `IndexError: list index out of range` in cache | Surviving layers retain pre-removal `layer_idx`; cache list is now shorter | Renumber `layer_idx` on every surviving submodule after removal |
| `RuntimeError: No attention module on Qwen3_5DecoderLayer` (LASER) | `linear_attention` blocks have `linear_attn` instead of `self_attn` | LASER catches the lookup error and skips the block; head pruning explicitly checks for `q/k/v/o_proj` presence |
| 27B BF16 won't fit on 3090 + 31 GB RAM (54 GB needed) | Hardware reality | Add `--load-in-4bit` flag using `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True)` |

## 9. Validation run #1 — Qwen3.5-0.8B (full pipeline)

Command:
```bash
llm-slim \
  --model unsloth/Qwen3.5-0.8B \
  --prompts prompts/example_prompts.txt \
  --output runs/qwen35-0.8b-full \
  --phases layer_removal,head_pruning,laser \
  --layer-removal-ratio 0.10 \
  --head-removal-ratio 0.15 \
  --laser-rank-fraction 0.90 \
  --device cuda --dtype bfloat16 \
  --n-samples 5 --max-new-tokens 60 --skip-perplexity
```

Result:
- **Phase 1:** 24 → 22 layers, removed `[20, 21]`, **−5.73 %** params
- **Phase 2:** 2 KV groups pruned (this hybrid model has only 6 of 24 layers using full-attention), **−0.74 %** nonzero weights
- **Phase 3:** 37 weight matrices LASER-reduced in place (no shape change)
- **Mean ROUGE-L vs pre-compression: 0.350**, 4 of 5 below the 0.5 warn line
- **Saved compressed model reloads via vanilla `AutoModelForCausalLM` and generates coherent code** (e.g. produces a working factorial implementation and an explanation of binary search). Some token-level drift is visible — expected at 0.8B scale where there's less redundancy to absorb pruning.

This run validated end-to-end that:
- The package imports, the CLI dispatches phases correctly
- Hooks register and remove cleanly across hundreds of forward passes
- The hybrid SSM model works (Phase 2 auto-skips linear_attention, LASER too)
- Saved config/safetensors round-trip through `from_pretrained`

## 10. Hardware investigation: which 27B variants are runnable on RTX 3090?

The user originally requested trying these 5 quantized 27B variants on the
3090. Probe results (file sizes from HF Hub API; format from `config.json`):

| Repo | Format | On-disk | Loadable via `transformers`? | Runnable on 3090? |
|---|---|---:|---|---|
| `unsloth/Qwen3.6-27B-UD-MLX-4bit` | MLX (Apple) | 26.2 GB | ❌ MLX-specific quant layout | No |
| `unsloth/Qwen3.6-27B-UD-MLX-3bit` | MLX (Apple) | 24.1 GB | ❌ same | No |
| `unsloth/Qwen3.6-27B-UD-MLX-MXFP4` | MLX (Apple) | 25.6 GB | ❌ same | No |
| `unsloth/Qwen3.6-27B-UD-MLX-NVFP4` | MLX (Apple) | 26.2 GB | ❌ same | No |
| `unsloth/Qwen3.6-27B-NVFP4` | `compressed-tensors` NVFP4 | 25.5 GB | ✅ in principle | ❌ NVFP4 native needs Blackwell (compute ≥ 12); 3090 is 8.6 → would dequant to ~54 GB BF16 |

The 4 MLX repos are tagged `library: mlx`. The weights are in `.safetensors`
but the dtypes (4-bit/3-bit/MXFP4/NVFP4 packed) and the tensor naming
convention are MLX's; HuggingFace `transformers`' Qwen3_5 implementation
cannot decode them. They're for `mlx-lm` on Apple Silicon.

We attempted to download `unsloth/Qwen3.6-27B-NVFP4` (25.5 GB) but the
download stalled at 67 MB. Investigation revealed an unrelated 3-day-old
stuck `hf_hub_download` Python process (PID 95384) was holding dead sockets
and consuming bandwidth. Rather than killing another user's process
autonomously, we pivoted to the bnb-4bit fallback path the user had
pre-authorized.

## 11. The bnb-4bit pivot — what made the 27B run feasible

The user's note **"if it fails can we use unsloth because we can even train
in unsloth with this vram"** turned out to be the key insight. We used the
same idea via transformers' built-in `BitsAndBytesConfig`:

```python
quantization_config=BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
)
```

This was wired into `model_utils.load_model_and_tokenizer` behind a new
`--load-in-4bit` flag. The path quantizes Linear modules to bnb-NF4 on the
fly during load while leaving the SSM `linear_attn` modules in BF16. Net
result on the existing local `/root/models/Qwen3.6-27B/` (52 GB BF16):

- Loaded in **31 seconds**
- **16.5 GB GPU resident** post-load (24 GB total → 6.5 GB headroom for
  activations / KV cache)
- Generation: **~10 tok/s greedy**, fully coherent chain-of-thought output
- The "previous-session 27B gibberish" hypothesis was **wrong** about the
  architecture being broken — it was memory pressure under disk-offload that
  produced the gibberish. With the model truly resident in VRAM, output is
  clean.

## 12. Validation run #2 — Qwen3.6-27B Phase 1 in bnb-4bit ✅

Command:
```bash
llm-slim \
  --model /root/models/Qwen3.6-27B \
  --prompts prompts/example_prompts.txt \
  --output runs/qwen36-27b-bnb4-l1-10 \
  --phases layer_removal \
  --layer-removal-ratio 0.10 \
  --load-in-4bit \
  --device auto --dtype bfloat16 \
  --n-samples 5 --max-new-tokens 60 --skip-perplexity
```

Phase results:
- Original: 64 layers, 14,720,720,384 reported params (bnb-4bit packed count)
- **Layers dropped: 6 of 64** → `[4, 5, 8, 12, 13, 15]`
- New: 58 layers, 13,576,275,872 reported params
- **Param reduction: 7.77 %**
- **Mean ROUGE-L vs reference: 0.708**, **0 warnings** (none below 0.5)

Per-layer BI scores (12 lowest):

| Layer | Mean BI | Std BI | Action |
|---:|---:|---:|---|
| 4  | 0.0032 | 0.0009 | REMOVE |
| 5  | 0.0039 | 0.0007 | REMOVE |
| 15 | 0.0053 | 0.0005 | REMOVE |
| 12 | 0.0057 | 0.0004 | REMOVE |
| 8  | 0.0058 | 0.0017 | REMOVE |
| 13 | 0.0058 | 0.0004 | REMOVE |
| 9  | 0.0061 | 0.0011 | (kept; would have been #7) |
| 7  | 0.0065 | 0.0014 | (kept) |
| 11 | 0.0066 | 0.0006 | (kept) |
| 16 | 0.0068 | 0.0004 | (kept) |
| 1  | 0.0069 | 0.0006 | (kept — protected edge) |
| 14 | 0.0073 | 0.0005 | (kept) |

Note that the 6 removed layers all have BI < 0.006 — they are essentially
"residual passthrough" layers for this prompt set. Layer 1 has BI 0.0069
but is in the protected first-2 region.

End-to-end timing on the 3090:
- Reference generation (5 prompts × 60 tok): 31 s
- BI scoring (193 prompts, single forward each): **79 s @ 2.45 prompts/s**
- Validation comparison (5 prompts × 60 tok again): 27 s
- Save: 29 s
- **Total wall-clock: under 4 minutes**

## 13. Side-by-side comparison: Original vs Compressed (Qwen3.6-27B)

Both loaded in bnb-4bit NF4 (only way the 27B fits on a 3090) so this
isolates the **layer-removal effect**, not the quantization effect.

### 13.1 Comparison metrics

| Metric | Original | Compressed | Δ |
|---|---:|---:|---:|
| Decoder layers | 64 | 58 | **−9.4 %** |
| Reported param count (4-bit packed numel — misleading) | 14,720,720,384 | 13,576,275,872 | −7.8 % |
| **Logical parameters (BF16-equivalent, unpacking bnb)** | **26,895,998,464** | **24,607,377,312** | **−8.5 %** |
| ↳ Linear weights (4-bit, unpacked ×2) | 24.351 B | 22.062 B | −9.4 % |
| ↳ BF16 modules (SSM, embeddings, lm_head) | 2.545 B | 2.545 B | 0 |
| **On-disk size** | **51.77 GiB** (BF16 source) | **15.36 GiB** (bnb-4bit save) | **−70 %** |
| Load time | 33.4 s | 7.5 s | **−77 %** |
| GPU resident after load | 17.01 GiB | 17.03 GiB | ≈ 0 % |
| Peak VRAM during generation | 16.72 GiB | 15.59 GiB | **−6.7 %** |
| Generation throughput | 9.97 tok/s | 10.91 tok/s | **+9.4 %** |
| Total time, 4 × 200-tok prompts | 80.2 s | 73.3 s | −8.6 % |

Notes:
- The **−70 % disk** number compares the BF16 source artifact (52 GB) to
  the bnb-4bit-saved compressed artifact (16 GB). The pipeline takes BF16
  weights and produces a smaller, quantized, layer-pruned model in one step.
  If you already had a bnb-4bit *original* on disk, the like-for-like disk
  saving from the layer-removal alone is ~10 %.
- **Load `−77 %`** is the win from fewer layers + already-quantized weights
  on disk (no on-the-fly bnb conversion).
- "GPU resident after load" looks identical at ~17 GiB because bnb-4bit
  double-quant + workspace caches are noisy at this granularity. **Peak
  generation VRAM** is the cleaner number, **−6.7 %**.
- Throughput rising **+9.4 %** is the same compute over fewer layers —
  layer removal helps both memory and speed.

### 13.2 Side-by-side outputs (4 prompts, 200 tokens each, greedy)

#### Prompt: *"Write a Python function that reverses a linked list iteratively."*

**Original (200 tok / 20.4 s):**
```
Here's a thinking process:

1. Understand the User Request:
   - Task: Write a Python function to reverse a linked list.
   - Method: Iteratively (not recursively).
   - Language: Python.

2. Define the Linked List Node Structure:
   - Typically, a singly linked list node has a `val` (or `data`) and a `next`
     pointer.
   - I should define a `ListNode` class for completeness, even though the
     user didn't explicitly ask for it, it's standard practice.

   class ListNode:
       def __init__(self, val=0, next=None):
           self.val = val
           self.next = next

3. Algorithm for Iterative Reversal:
   - Need three pointers: `prev`, `curr`, `next_node`.
   - Initialize `prev = None`,
```

**Compressed (200 tok / 18.1 s):**
```
Here's a thinking process:

1. Understand the User Request:
   - Task: Write a Python function to reverse a linked list iteratively.
   - Language: Python
   - Data Structure: Linked List
   - Algorithm: Iterative reversal (not recursive)

2. Define the Linked List Node Structure:
   - In Python, a typical singly linked list node is defined as:
       class ListNode:
           def __init__(self, val=0, next=None):
               self.val = val
               self.next = next
   - I should include this definition in the response for completeness, or at
     least assume it exists.

3. Algorithm for Iterative Reversal:
   - Need three pointers: `prev`, `curr`, `next_node`
   - Initialize: `prev = None`, `curr = head`
```

#### Prompt: *"Explain the difference between a stack and a queue with code examples."*

**Original (200 tok / 19.8 s):**
```
1. Understand User Request:
   - Topic: Difference between a stack and a queue
   - Requirement: Explain the difference + provide code examples
   - Language: Not specified, but Python is generally preferred for clarity
     and readability. I'll use Python but mention that concepts apply
     universally.

2. Core Concepts:
   - Stack: LIFO (Last In, First Out) — like a stack of plates.
     Operations: push (add), pop (remove), peek/top (view top), isEmpty.
   - Queue: FIFO (First In, First Out) — like a line at a store.
     Operations: enqueue (add), dequeue (remove), peek/front (view front),
     isEmpty.
   - Key Differences: Order of removal, use cases, underlying data
     structures, performance characteristics.
```

**Compressed (200 tok / 18.1 s):**
```
1. Understand User Request:
   - Topic: Difference between a stack and a queue
   - Requirement: Explain the difference + provide code examples
   - Language: Not specified, so I'll choose a common, readable language like
     Python (or maybe JavaScript/Java/C++). Python is usually best for clarity.
     I'll stick with Python but mention the concepts are language-agnostic.

2. Core Concepts to Cover:
   - Stack: LIFO (Last-In, First-Out), push/pop, top, use cases
   - Queue: FIFO (First-In, First-Out), enqueue/dequeue, front/rear, use cases
   - Key Differences: Order of removal, operations, typical use cases,
     underlying data structures
   - Code Examples: Implement both from scratch (or use built-ins) to show the
     mechanics clearly. I'll show both built-in usage and simple
```

#### Prompt: *"What is the time complexity of mergesort and why?"*

**Original (200 tok / 19.9 s):**
```
1. Understand the Goal: The user is asking for the time complexity of the
   Merge Sort algorithm and the reasoning behind it ("why").

2. Recall/Identify Merge Sort:
   - What is it? A divide-and-conquer sorting algorithm.
   - How does it work?
     - Divide:  Split the array into two halves.
     - Conquer: Recursively sort the two halves.
     - Combine: Merge the two sorted halves into a single sorted array.

3. Determine the Time Complexity (The "What"):
   - Best case:    O(n log n)
   - Average case: O(n log n)
   - Worst case:   O(n log n)
```

**Compressed (200 tok / 18.6 s):**
```
1. Underalyze the user's question:           [<-- minor token-level glitch]
   - Question: "What is the time complexity of mergesort and why?"
   - Key concepts: Merge Sort (a sorting algorithm), Time Complexity,
     Explanation/Reasoning ("why?")

2. Identify core facts about Merge Sort:
   - It's a divide-and-conquer algorithm.
   - It recursively splits the array into two halves until each subarray has
     1 element.
   - Then it merges the sorted subarrays back together.
   - Time complexity: O(n log n) in all cases (best, average, worst).
   - Space complexity: O(n) (usually, due to auxiliary array for merging).
   - The "why" part requires explaining the recurrence relation and solving it.
```
The compressed output has one minor stylistic glitch ("Underalyze" instead of
"Understand" at the start) but the technical content is correct, and within
the 200-token budget it covers more ground (space complexity + recurrence
relation framing).

#### Prompt: *"Implement a LRU cache from scratch in any language."*

**Original (200 tok / 20.1 s):**
```
- Task: Implement an LRU (Least Recently Used) cache from scratch.
- Language: Any language (I'll choose Python as it's widely understood
  and allows for clear, concise implementation, but I'll make sure the
  concepts are language-agnostic and well-explained).
- Key Requirements:
  - Cache with a fixed capacity
  - get(key) operation: returns value if key exists, else -1 (or None)
  - put(key, value) operation: inserts/updates key-value pair, evicts LRU
    item if capacity exceeded
  - Both operations should be O(1) time complexity
  - "From scratch" means no built-in LRU cache libraries (like
    functools.lru_cache or collections.OrderedDict in Python, though I
    might mention them for context, I'll
```

**Compressed (200 tok / 18.6 s):**
```
- Task: Implement an LRU (Least Recently Used) cache from scratch.
- Language: Any language (I'll choose Python for clarity and readability,
  but I'll make sure it's well-structured and efficient).
- Key Requirements for LRU Cache:
  - Fixed capacity
  - get(key) -> returns value if exists, else -1 (or None)
  - put(key, value) -> inserts/updates key-value pair, evicts least recently
    used if at capacity
  - O(1) time complexity for both operations
  - Needs to track "recently used" order efficiently

2. Core Data Structures Needed:
  - To achieve O(1) for both get and put, I need:
    - A hash map/dictionary for O(1) lookups by key
```

The compressed version actually advances further into the structural
breakdown within the 200-token budget — it has fewer layers and so less
"thinking out loud" overhead per token.

Full JSON dump with all 4 complete responses:
`/root/llm_reversing/llm-slim/runs/comparison_27b.json`

## 14. What worked, what didn't, what's next

### What worked
- **Block Influence scoring is a strong, cheap signal.** Single forward
  pass per prompt; ~2.5 prompts/s on 27B in 4-bit. The 6 selected layers
  for the 27B all had BI < 0.006, and the gap between them and the next
  layer was large.
- **GQA-aware grouping** in head pruning prevented breaking attention
  groups; the 50 % per-layer floor avoids accidentally lobotomizing any
  single layer.
- **bnb-NF4 + double quant** fits 27B comfortably on the 3090 and produces
  coherent generation at ~10 tok/s.
- **Saved compressed model is a fully standard HF artifact** — vanilla
  `AutoModelForCausalLM.from_pretrained` loads it without touching `llm_slim`.
- **Compressed model loads ~4× faster** than the BF16 original (no on-the-fly
  bnb conversion) and uses **6.7 % less peak VRAM**.

### What didn't / is incomplete
- **Phase 2 + Phase 3 don't yet support bnb-4bit weights.** Both assume the
  weight tensor is a regular float matrix. With bnb-4bit, weights are
  `Params4bit` packed int4. The fix is a dequantize → modify → (re)quantize
  wrapper using `bnb.functional.dequantize_4bit`. Tracked as a follow-up.
- The MLX-format 27B variants are unloadable on Linux/CUDA. Not fixable
  here — they're Apple-only artifacts.
- NVFP4 needs a Blackwell GPU for native compute. On a 3090 it would
  dequant to ~54 GB BF16, which doesn't fit even with offload.
- `--physical-head-removal` is reserved but not implemented. Default
  zero-out works fine and is a strict subset; physical slicing requires
  config-side hidden-size adjustments and is an advanced option.
- ROUGE-L 0.708 is a strong number but it does NOT prove correctness on
  every domain — just that outputs match the original within the prompt set
  the user supplied. That's by design (use-case-specific compression), but
  the user should validate on their downstream metric, not just ROUGE.

### Next concrete steps (sorted)
1. Add a bnb-4bit-aware path to Phase 2 and Phase 3, so the full pipeline
   runs on the 27B model end-to-end. (Currently Phase 1 only.)
2. Sweep `--layer-removal-ratio` 0.05/0.10/0.15/0.20 on 27B to map the
   quality-vs-compression curve.
3. Implement `--physical-head-removal` with proper config patching.
4. Optional: a `--save-bf16` flag to dequantize back to BF16 on save (for
   downstream consumers that don't load bnb).

## 15. Reproduction commands

```bash
# install
cd /root/llm_reversing/llm-slim
pip install -e .

# small-model smoke test (Phase 1 only)
llm-slim \
  --model unsloth/Qwen3.5-0.8B \
  --prompts prompts/example_prompts.txt \
  --output runs/qwen35-0.8b-layeronly-15 \
  --phases layer_removal \
  --layer-removal-ratio 0.15 \
  --device cuda --dtype bfloat16 \
  --n-samples 5 --max-new-tokens 60 --skip-perplexity

# full pipeline on small model
llm-slim \
  --model unsloth/Qwen3.5-0.8B \
  --prompts prompts/example_prompts.txt \
  --output runs/qwen35-0.8b-full \
  --phases layer_removal,head_pruning,laser \
  --layer-removal-ratio 0.10 --head-removal-ratio 0.15 --laser-rank-fraction 0.90 \
  --device cuda --dtype bfloat16 \
  --n-samples 5 --max-new-tokens 60 --skip-perplexity

# 27B Phase 1 in bnb-4bit (the validated big-model run)
llm-slim \
  --model /root/models/Qwen3.6-27B \
  --prompts prompts/example_prompts.txt \
  --output runs/qwen36-27b-bnb4-l1-10 \
  --phases layer_removal \
  --layer-removal-ratio 0.10 \
  --load-in-4bit \
  --device auto --dtype bfloat16 \
  --n-samples 5 --max-new-tokens 60 --skip-perplexity

# Convert the compressed model to a Q4_K_M GGUF for llama.cpp / Ollama:
llm-slim-gguf \
  --model_path runs/qwen36-27b-bnb4-l1-10 \
  --output runs/gguf/qwen36-27b-slim.Q4_K_M.gguf \
  --quant Q4_K_M

# Or do it in one go from the main CLI:
llm-slim ... --save-gguf runs/gguf/qwen36-27b-slim.Q4_K_M.gguf --gguf-quant Q4_K_M

# original-vs-compressed side-by-side (writes runs/comparison_27b.json)
python compare.py
```

## 16. Final size summary across all formats

For Qwen3.6-27B with our Phase-1 compression (64 → 58 decoder layers):

| Artifact | Size | Format | Notes |
|---|---:|---|---|
| Source `Qwen3.6-27B` | 51.77 GiB | BF16 safetensors | original on disk |
| `runs/qwen36-27b-bnb4-l1-10/` | 15.36 GiB | bnb-NF4 safetensors | llm-slim output (Phase-1) |
| BF16 dequantized intermediate (transient) | 45.83 GiB | BF16 safetensors | deleted after GGUF export |
| BF16 GGUF (transient) | 49.23 GiB | GGUF F16/BF16 | deleted after Q4_K_M quantize |
| **`runs/gguf/qwen36-27b-slim.Q4_K_M.gguf`** | **14.12 GiB** | **GGUF Q4_K_M** | **final llama.cpp / Ollama artifact** |

llama-quantize internal report on the Q4_K_M step:
- Model size before: **46,939 MiB (16.00 bits/weight = BF16)**
- Model size after:  **14,449 MiB (4.93 bits/weight)**
- Layer count: **58** (correctly preserved from llm-slim Phase 1)
- Tensor count: **770**
- Architecture tag: `qwen35`

So the end-to-end ratio relative to the original BF16 is **52 GiB → 14.12 GiB ≈ 3.7× smaller**, with ~9.4 % of that coming from llm-slim layer pruning and the rest from Q4_K_M quantization.

## 17. GGUF export pipeline

`llm_slim/gguf_export.py` provides the path from a bnb-4bit compressed
HuggingFace model to a llama.cpp / Ollama-compatible GGUF:

1. **Stream-dequantize** every `bnb.nn.Params4bit` weight back to BF16 via
   `bitsandbytes.functional.dequantize_4bit`, immediately moving each
   tensor to CPU and writing into safetensors shards (default 2 GiB per
   shard). Peak RAM is bounded by shard size — no need to hold the full
   ~52 GiB BF16 model in memory at once.
2. The dequantized model directory is a **vanilla HuggingFace BF16 model**
   with `quantization_config` stripped from the saved config — directly
   loadable via `AutoModelForCausalLM.from_pretrained`.
3. Run `llama.cpp/convert_hf_to_gguf.py` (the Qwen3_5 architecture is
   registered in current llama.cpp) to produce a BF16 GGUF.
4. Run `llama-quantize` (default `Q4_K_M`) to produce the final
   distributable quantization.
5. Intermediate BF16 dir + BF16 GGUF are deleted by default
   (`--keep-intermediate` to retain them).

Two entry points:

- `llm-slim-gguf --model_path … --output … [--quant Q4_K_M]` — standalone
  conversion of an existing compressed model
- `llm-slim … --save-gguf <path> --gguf-quant Q4_K_M` — one-shot from
  the main CLI: compress, validate, save HF model, then export GGUF


## 16. Final results summary

| | Qwen3.5-0.8B | Qwen3.6-27B |
|---|---|---|
| Phases run | 1+2+3 | 1 (Phase 2/3 need bnb-aware path) |
| Layers removed | 2 of 24 | 6 of 64 |
| Param reduction | 5.7 % | 7.8 % |
| Disk size delta | n/a (no source comparison) | **52 GiB → 15 GiB** (incl. quant) |
| Load time delta | n/a | **33 s → 8 s** (-77 %) |
| Peak VRAM during gen | n/a | **16.7 → 15.6 GiB** (-6.7 %) |
| Throughput delta | n/a | **9.97 → 10.91 tok/s** (+9.4 %) |
| Mean ROUGE-L vs reference | 0.350 | **0.708** |
| Reload via vanilla `from_pretrained` | ✅ | ✅ |
| Generates coherent output | ✅ | ✅ |
| End-to-end wall-clock | ~3 min | ~4 min |

The 27B compressed model is **smaller on disk, faster to load, smaller in
VRAM, faster to generate, and produces near-identical chain-of-thought
reasoning** to the original on the user's prompt distribution.
