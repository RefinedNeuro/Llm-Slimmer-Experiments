"""Quick load + forward-pass probe for Qwen3.6-27B in bnb-4bit on RTX 3090."""

import time, torch, gc
from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

MODEL = "/root/models/Qwen3.6-27B"

print("Loading config...")
cfg = AutoConfig.from_pretrained(MODEL, trust_remote_code=True)
if hasattr(cfg, "text_config"):
    for k, v in vars(cfg.text_config).items():
        if not hasattr(cfg, k):
            setattr(cfg, k, v)
print(f"  num_hidden_layers={cfg.num_hidden_layers}  hidden_size={cfg.hidden_size}")

tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)

bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
)

t0 = time.time()
print("Loading model in bnb-4bit (this will take a few minutes)...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL,
    config=cfg,
    quantization_config=bnb,
    device_map="auto",
    trust_remote_code=True,
)
model.eval()
print(f"  loaded in {time.time() - t0:.1f}s")

# Memory snapshot
free, total = torch.cuda.mem_get_info(0)
print(f"  GPU free: {free/2**30:.2f} GB / {total/2**30:.2f} GB total")
print(f"  GPU allocated: {torch.cuda.memory_allocated(0)/2**30:.2f} GB")
print(f"  GPU reserved:  {torch.cuda.memory_reserved(0)/2**30:.2f} GB")

prompt = "Write a Python function that reverses a linked list iteratively."
text = tok.apply_chat_template(
    [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
)
inputs = tok(text, return_tensors="pt").to(0)
print(f"\nGenerating ({inputs['input_ids'].shape[1]} input tokens)...")
t0 = time.time()
with torch.no_grad():
    out = model.generate(
        **inputs,
        max_new_tokens=80,
        do_sample=False,
        pad_token_id=tok.pad_token_id or tok.eos_token_id,
    )
dt = time.time() - t0
new_tokens = out.shape[1] - inputs["input_ids"].shape[1]
print(f"  generated {new_tokens} tokens in {dt:.1f}s ({new_tokens/dt:.1f} tok/s)")
print("--- OUTPUT ---")
print(tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
