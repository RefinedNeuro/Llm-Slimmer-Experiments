"""
CPU-only inference loader for SVD-compressed models.
Uses mmap'd safetensors and per-tensor incremental loading to keep peak memory
bounded. Slow inference, but fits in 31GB RAM + swap on this box.

Usage:
    python svd_model_cpu.py \
        --model_path /root/models/Qwen3.6-27B-FP8-svd-50 \
        --prompt "Hello"
"""

import argparse
import gc
import torch
import torch.nn as nn
from pathlib import Path
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer
from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING
from accelerate import init_empty_weights
from accelerate.utils import set_module_tensor_to_device


class SVDLinear(nn.Module):
    def __init__(self, in_features: int, rank: int, out_features: int, has_bias: bool = False):
        super().__init__()
        self.down = nn.Linear(in_features, rank, bias=False)
        self.up = nn.Linear(rank, out_features, bias=has_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(self.down(x))


def _normalize_ckpt_key(k: str) -> str:
    return k.replace("model.language_model.", "model.", 1)


def _model_param_to_ckpt_key(name: str) -> str:
    if name.endswith(".up.weight"):
        name = name[: -len(".up.weight")] + ".svd_A.weight"
    elif name.endswith(".down.weight"):
        name = name[: -len(".down.weight")] + ".svd_B.weight"
    return name.replace("model.", "model.language_model.", 1)


def load_svd_cpu(model_path: str, dtype: torch.dtype = torch.bfloat16) -> nn.Module:
    model_path = Path(model_path)
    shard_files = sorted(model_path.glob("*.safetensors"))
    print(f"Opening {len(shard_files)} shard(s) (mmap)...")

    handles = [safe_open(str(f), framework="pt") for f in shard_files]
    key_to_handle = {}
    for h in handles:
        for k in h.keys():
            key_to_handle[k] = h

    # Discover SVD pairs and shapes from metadata only.
    svd_shapes = {}
    bias_keys = set()
    for k in key_to_handle:
        norm = _normalize_ckpt_key(k)
        if ".svd_A.weight" in norm:
            base = norm.replace(".svd_A.weight", "")
            shape = tuple(key_to_handle[k].get_slice(k).get_shape())
            svd_shapes.setdefault(base, {})["A"] = shape
        elif ".svd_B.weight" in norm:
            base = norm.replace(".svd_B.weight", "")
            shape = tuple(key_to_handle[k].get_slice(k).get_shape())
            svd_shapes.setdefault(base, {})["B"] = shape
        elif norm.endswith(".bias"):
            bias_keys.add(norm.replace(".bias", ""))
    print(f"SVD pairs: {len(svd_shapes)}")

    # Build skeleton on meta.
    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    if hasattr(config, "text_config"):
        for k, v in vars(config.text_config).items():
            if not hasattr(config, k):
                setattr(config, k, v)
    model_cls = MODEL_FOR_CAUSAL_LM_MAPPING[type(config)]

    with init_empty_weights():
        model = model_cls(config)
        for base, shapes in svd_shapes.items():
            out_f, rank = shapes["A"]
            rank2, in_f = shapes["B"]
            assert rank == rank2
            parts = base.split(".")
            parent = model
            for p in parts[:-1]:
                parent = getattr(parent, p)
            setattr(parent, parts[-1],
                    SVDLinear(in_f, rank, out_f, has_bias=(base in bias_keys)))

    print("Loading parameters incrementally to CPU...")
    n = 0
    for name, param in model.named_parameters():
        ckpt_key = _model_param_to_ckpt_key(name)
        if ckpt_key not in key_to_handle:
            continue
        tensor = key_to_handle[ckpt_key].get_tensor(ckpt_key).to(dtype)
        set_module_tensor_to_device(model, name, "cpu", value=tensor)
        del tensor
        n += 1
        if n % 200 == 0:
            print(f"  {n} params loaded")
            gc.collect()

    for name, _ in list(model.named_buffers()):
        ckpt_key = _model_param_to_ckpt_key(name)
        if ckpt_key not in key_to_handle:
            continue
        tensor = key_to_handle[ckpt_key].get_tensor(ckpt_key)
        set_module_tensor_to_device(model, name, "cpu", value=tensor)

    print(f"Total params loaded: {n}")
    if getattr(model.config, "tie_word_embeddings", False):
        model.tie_weights()
    model.eval()
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--prompt", type=str, default="Hello")
    parser.add_argument("--max_new_tokens", type=int, default=200)
    parser.add_argument("--dtype", type=str, default="bfloat16",
                        choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--greedy", action="store_true")
    args = parser.parse_args()

    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16,
             "float32": torch.float32}[args.dtype]

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    model = load_svd_cpu(args.model_path, dtype=dtype)

    messages = [{"role": "user", "content": args.prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt")

    print(f"\nPrompt:\n{args.prompt}\n\nGenerating ({args.max_new_tokens} tokens)...\n")
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=not args.greedy,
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
