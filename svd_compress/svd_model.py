"""
Inference wrapper for SVD-compressed model.
Loads A and B matrices and reconstructs linear layers as SVDLinear(B_proj → A_proj).

Usage:
    python svd_model.py \
        --model_path /root/models/Qwen3.6-27B-FP8-svd-25 \
        --prompt "Write a Python function to sort a list of dictionaries by a key"
"""

import argparse
import torch
import torch.nn as nn
from pathlib import Path
from safetensors.torch import load_file
from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM
from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING


class SVDLinear(nn.Module):
    """Reconstructed linear layer from SVD factors: forward(x) = A @ (B @ x^T)."""

    def __init__(self, in_features: int, rank: int, out_features: int, has_bias: bool = False):
        super().__init__()
        # B: (rank, in_features) — projects down
        # A: (out_features, rank) — projects up
        self.down = nn.Linear(in_features, rank, bias=False)
        self.up = nn.Linear(rank, out_features, bias=has_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(self.down(x))


def load_svd_model(
    model_path: str,
    device: str = "cuda",
    dtype: torch.dtype = torch.float16,
) -> nn.Module:
    model_path = Path(model_path)

    shard_files = sorted(model_path.glob("model*.safetensors"))
    if not shard_files:
        shard_files = sorted(model_path.glob("*.safetensors"))

    print(f"Loading {len(shard_files)} shard(s)...")
    all_weights: dict[str, torch.Tensor] = {}
    for sf in shard_files:
        all_weights.update(load_file(str(sf), device="cpu"))

    svd_A: dict[str, torch.Tensor] = {}
    svd_B: dict[str, torch.Tensor] = {}
    regular: dict[str, torch.Tensor] = {}

    # The Qwen3_5 multimodal safetensors prefix tensor names with
    # `model.language_model.` but the text-only `Qwen3_5ForCausalLM` model
    # stores them under `model.`. Strip the prefix to match.
    def normalize(k: str) -> str:
        return k.replace("model.language_model.", "model.", 1)

    for name, tensor in all_weights.items():
        norm = normalize(name)
        if ".svd_A.weight" in norm:
            svd_A[norm.replace(".svd_A.weight", "")] = tensor
        elif ".svd_B.weight" in norm:
            svd_B[norm.replace(".svd_B.weight", "")] = tensor
        else:
            regular[norm] = tensor

    print(f"SVD layers: {len(svd_A)}  |  Regular tensors: {len(regular)}")

    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    # Use the auto-mapping directly to avoid `from_config` picking a multimodal
    # variant from `config.architectures` when the saved weights are text-only.
    model_cls = MODEL_FOR_CAUSAL_LM_MAPPING[type(config)]
    # Qwen3_5ForCausalLM internally instantiates Qwen3_5TextModel(config) but
    # reads attributes (vocab_size, hidden_size, ...) that live on
    # `config.text_config`. Flatten them onto the parent before init.
    if hasattr(config, "text_config"):
        for k, v in vars(config.text_config).items():
            if not hasattr(config, k):
                setattr(config, k, v)
    with torch.device("meta"):
        model = model_cls(config)

    # First pass: replace target Linear modules with empty SVDLinear (still on
    # meta). Don't assign weights yet — to_empty() below would wipe them.
    bias_tensors: dict[str, torch.Tensor] = {}
    for base_name in svd_A:
        if base_name not in svd_B:
            raise ValueError(f"Missing svd_B for {base_name}")
        A_shape = svd_A[base_name].shape   # (out_features, rank)
        B_shape = svd_B[base_name].shape   # (rank, in_features)
        out_features, rank = A_shape
        rank2, in_features = B_shape
        assert rank == rank2, f"rank mismatch for {base_name}: {rank} vs {rank2}"

        bias_key = f"{base_name}.bias"
        bias = regular.pop(bias_key, None)
        has_bias = bias is not None
        if has_bias:
            bias_tensors[base_name] = bias

        parts = base_name.split(".")
        parent = model
        for part in parts[:-1]:
            parent = getattr(parent, part)
        setattr(parent, parts[-1], SVDLinear(in_features, rank, out_features, has_bias))

    # Materialize all meta tensors on the target device.
    model = model.to_empty(device=device)

    # Now safely populate SVDLinear weights (post-materialization).
    for base_name, A in svd_A.items():
        B = svd_B[base_name]
        parts = base_name.split(".")
        parent = model
        for part in parts[:-1]:
            parent = getattr(parent, part)
        layer = getattr(parent, parts[-1])
        with torch.no_grad():
            layer.up.weight.copy_(A.to(device=device, dtype=layer.up.weight.dtype))
            layer.down.weight.copy_(B.to(device=device, dtype=layer.down.weight.dtype))
            if base_name in bias_tensors:
                layer.up.bias.copy_(
                    bias_tensors[base_name].to(device=device, dtype=layer.up.bias.dtype)
                )

    # Load remaining regular weights.
    missing, unexpected = model.load_state_dict(regular, strict=False)
    if unexpected:
        print(f"Unexpected keys (not in model): {len(unexpected)} (first: {unexpected[:3]})")
    if missing:
        real_missing = [k for k in missing
                        if not any(k.startswith(b + ".") for b in svd_A.keys())
                        and k != "lm_head.weight"]  # tied below
        if real_missing:
            print(f"State_dict keys not loaded: {len(real_missing)} "
                  f"(first: {real_missing[:3]})")

    # to_empty broke parameter tying — re-tie if needed.
    if getattr(model.config, "tie_word_embeddings", False):
        model.tie_weights()

    model = model.to(dtype=dtype)
    model.eval()
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--prompt", type=str, default="What is machine learning?")
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dtype", type=str, default="float16",
                        choices=["float16", "bfloat16", "float32"])
    args = parser.parse_args()

    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    dtype = dtype_map[args.dtype]

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    model = load_svd_model(args.model_path, device=args.device, dtype=dtype)

    messages = [{"role": "user", "content": args.prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(args.device)

    print(f"\nPrompt: {args.prompt}\n")
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
        )

    response = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True,
    )
    print(f"Response:\n{response}")


if __name__ == "__main__":
    main()
