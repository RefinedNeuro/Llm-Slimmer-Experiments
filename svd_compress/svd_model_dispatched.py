"""
Multi-device inference loader for SVD-compressed models too large for one device.
Splits the model across GPU + CPU using accelerate's dispatch hooks.

Usage:
    python svd_model_dispatched.py \
        --model_path /root/models/Qwen3.6-27B-FP8-svd-50 \
        --prompt "Write a Python function to sort dicts by a key" \
        --max_gpu_mem 22GiB
"""

import argparse
import gc
import torch
import torch.nn as nn
from pathlib import Path
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer
from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING
from accelerate import init_empty_weights, dispatch_model
from accelerate.utils import infer_auto_device_map, set_module_tensor_to_device


class SVDLinear(nn.Module):
    def __init__(self, in_features: int, rank: int, out_features: int, has_bias: bool = False):
        super().__init__()
        self.down = nn.Linear(in_features, rank, bias=False)
        self.up = nn.Linear(rank, out_features, bias=has_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(self.down(x))


def _normalize_ckpt_key(k: str) -> str:
    """`model.language_model.X` → `model.X` for the text-only model."""
    return k.replace("model.language_model.", "model.", 1)


def _model_param_to_ckpt_key(name: str) -> str:
    """
    Map a model parameter name back to a checkpoint key.
    `...gate_proj.up.weight`   → `...gate_proj.svd_A.weight`
    `...gate_proj.down.weight` → `...gate_proj.svd_B.weight`
    Then re-add the `language_model.` prefix our checkpoints use.
    """
    if name.endswith(".up.weight"):
        name = name[: -len(".up.weight")] + ".svd_A.weight"
    elif name.endswith(".down.weight"):
        name = name[: -len(".down.weight")] + ".svd_B.weight"
    elif name.endswith(".up.bias"):
        name = name[: -len(".up.bias")] + ".bias"
    return name.replace("model.", "model.language_model.", 1)


def load_svd_model_dispatched(
    model_path: str,
    dtype: torch.dtype = torch.bfloat16,
    max_gpu_mem: str = "22GiB",
    max_cpu_mem: str = "22GiB",
    no_split_classes: list[str] | None = None,
) -> nn.Module:
    model_path = Path(model_path)
    shard_files = sorted(model_path.glob("*.safetensors"))
    print(f"Opening {len(shard_files)} shard(s) (mmap)...")

    # Open all shards memory-mapped — no bulk read.
    handles = [safe_open(str(f), framework="pt") for f in shard_files]
    key_to_handle: dict[str, "safe_open"] = {}
    for h in handles:
        for k in h.keys():
            key_to_handle[k] = h

    # Discover SVD pairs and their shapes (from safetensors metadata only).
    svd_shapes: dict[str, dict[str, tuple]] = {}
    bias_keys: set[str] = set()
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

    print(f"SVD pairs detected: {len(svd_shapes)}")

    # Build empty skeleton.
    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    if hasattr(config, "text_config"):
        for k, v in vars(config.text_config).items():
            if not hasattr(config, k):
                setattr(config, k, v)
    model_cls = MODEL_FOR_CAUSAL_LM_MAPPING[type(config)]

    with init_empty_weights():
        model = model_cls(config)
        # Replace target Linear modules with empty SVDLinear (still on meta).
        for base, shapes in svd_shapes.items():
            out_f, rank = shapes["A"]
            rank2, in_f = shapes["B"]
            assert rank == rank2, f"rank mismatch for {base}: {rank} vs {rank2}"
            parts = base.split(".")
            parent = model
            for p in parts[:-1]:
                parent = getattr(parent, p)
            setattr(parent, parts[-1],
                    SVDLinear(in_f, rank, out_f, has_bias=(base in bias_keys)))

    # Decide where each module goes.
    if no_split_classes is None:
        no_split_classes = []
        for cls_name in ["Qwen3_5DecoderLayer", "Qwen3_5TextDecoderLayer"]:
            try:
                no_split_classes.append(cls_name)
            except Exception:
                pass

    device_map = infer_auto_device_map(
        model,
        max_memory={0: max_gpu_mem, "cpu": max_cpu_mem},
        no_split_module_classes=no_split_classes,
        dtype=dtype,
    )
    # The lm_head weight is tied to embed_tokens (vocab_size × hidden_size,
    # ~2.5 GiB here). If they end up on different devices, dispatch_model
    # repeatedly copies the weight per forward, ballooning GPU memory.
    # Force both to GPU.
    if "lm_head" in device_map:
        device_map["lm_head"] = 0
    if "model.embed_tokens" in device_map:
        device_map["model.embed_tokens"] = 0
    n_cuda = sum(1 for v in device_map.values() if v == 0)
    n_cpu = sum(1 for v in device_map.values() if v == "cpu")
    n_disk = sum(1 for v in device_map.values() if v == "disk")
    print(f"Device map: cuda:0={n_cuda} modules, cpu={n_cpu}, disk={n_disk}")
    # Sanity: estimate memory per device.
    bytes_per_dtype = {torch.float16: 2, torch.bfloat16: 2, torch.float32: 4}[dtype]
    per_dev_bytes = {0: 0, "cpu": 0, "disk": 0}
    for name, param in model.named_parameters():
        # Find which device this param lands on
        best = ""
        for mod in device_map:
            if name == mod or name.startswith(mod + "."):
                if len(mod) > len(best):
                    best = mod
        d = device_map[best] if best else 0
        per_dev_bytes[d] = per_dev_bytes.get(d, 0) + param.numel() * bytes_per_dtype
    print(f"Estimated bytes: cuda:0={per_dev_bytes.get(0,0)/2**30:.2f}GiB  "
          f"cpu={per_dev_bytes.get('cpu',0)/2**30:.2f}GiB  "
          f"disk={per_dev_bytes.get('disk',0)/2**30:.2f}GiB")

    def device_for(param_name: str):
        # Find longest module-name prefix in device_map.
        best = ""
        for mod in device_map:
            if param_name == mod or param_name.startswith(mod + "."):
                if len(mod) > len(best):
                    best = mod
        return device_map[best] if best else 0

    offload_dir = Path(model_path).parent / f"{Path(model_path).name}.offload"
    offload_dir.mkdir(exist_ok=True)

    # Materialize params one by one to their target devices, reading from mmap.
    # For "disk" targets we still load to CPU first; dispatch_model will then
    # serialize them to offload_dir.
    param_count = 0
    skipped: list[str] = []
    for name, param in model.named_parameters():
        ckpt_key = _model_param_to_ckpt_key(name)
        if ckpt_key not in key_to_handle:
            skipped.append(name)
            continue
        target = device_for(name)
        load_target = "cpu" if target == "disk" else target
        tensor = key_to_handle[ckpt_key].get_tensor(ckpt_key).to(dtype)
        set_module_tensor_to_device(model, name, load_target, value=tensor)
        param_count += 1
        if param_count % 100 == 0:
            print(f"  Loaded {param_count} params...")
            gc.collect()

    for name, buf in list(model.named_buffers()):
        ckpt_key = _model_param_to_ckpt_key(name)
        if ckpt_key not in key_to_handle:
            continue
        target = device_for(name)
        if target == "disk":
            continue
        tensor = key_to_handle[ckpt_key].get_tensor(ckpt_key)
        set_module_tensor_to_device(model, name, target, value=tensor)

    print(f"Materialized {param_count} parameters; skipped {len(skipped)}")

    # Tie lm_head to embed_tokens if needed (after we've placed embed_tokens).
    if getattr(model.config, "tie_word_embeddings", False):
        model.tie_weights()

    # Add cross-device hooks so a forward pass moves activations as needed.
    model = dispatch_model(
        model,
        device_map=device_map,
        offload_dir=str(offload_dir),
    )
    model.eval()
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--prompt", type=str, default="What is machine learning?")
    parser.add_argument("--max_new_tokens", type=int, default=200)
    parser.add_argument("--max_gpu_mem", type=str, default="22GiB")
    parser.add_argument("--max_cpu_mem", type=str, default="22GiB")
    parser.add_argument("--dtype", type=str, default="bfloat16",
                        choices=["bfloat16", "float16"])
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--greedy", action="store_true")
    args = parser.parse_args()

    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16}[args.dtype]

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    model = load_svd_model_dispatched(
        args.model_path,
        dtype=dtype,
        max_gpu_mem=args.max_gpu_mem,
        max_cpu_mem=args.max_cpu_mem,
    )

    messages = [{"role": "user", "content": args.prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(0)

    print(f"\nPrompt:\n{args.prompt}\n\nGenerating ({args.max_new_tokens} tokens)...\n")
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=not args.greedy,
            temperature=args.temperature if not args.greedy else 1.0,
            top_p=0.9,
        )

    response = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True,
    )
    print(f"Response:\n{response}")


if __name__ == "__main__":
    main()
