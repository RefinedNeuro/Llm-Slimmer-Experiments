# LLM Reversing Experiments

This repository contains local experiments around post-training LLM compression.
The main shareable project is [`llm-slim`](./llm-slim): a prompt-targeted
compression CLI for HuggingFace decoder-only language models.

## Main Project

[`llm-slim`](./llm-slim) removes or weakens model structure after training,
using only a representative prompt file:

- Block Influence layer removal
- GQA-aware attention KV-group pruning
- LASER-style low-rank reconstruction
- optional bnb 4-bit loading for large models
- optional GGUF export through llama.cpp tooling

The current experiment focused on Qwen3.6-27B on a single RTX 3090. The
compression pipeline ran successfully, produced a GGUF, and the GGUF loaded in
llama.cpp. A HumanEval rerun showed that the tested settings were too aggressive
for code generation: the slim model was much faster, but pass@1 dropped from
78.05% to 50.00%.

See:

- [llm-slim README](./llm-slim/README.md)
- [Experiment findings](./llm-slim/docs/EXPERIMENTS.md)

## Repository Notes

The `svd_compress/` folder contains earlier SVD exploration scripts. They are
kept as historical context, while `llm-slim/` is the maintained project surface.

Generated model files, GGUF files, benchmark samples, and run directories are
ignored by git. Public reports should be summarized in docs rather than checked
in with multi-GB artifacts.

## License

MIT. See [LICENSE](./LICENSE).
