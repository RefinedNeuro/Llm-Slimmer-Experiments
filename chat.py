#!/usr/bin/env python3
"""Interactive chat with the compressed Qwen3.6-27B model."""

import argparse
import sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_PATH = "llm-slim/runs/qwen36-27b-bnb4-l1-10"


def load_model(model_path: str, load_in_4bit: bool, device: str):
    print(f"Loading tokenizer from {model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

    print(f"Loading model ({'4-bit' if load_in_4bit else 'bfloat16'})...")
    kwargs = dict(
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    )
    if load_in_4bit:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True)
        kwargs["device_map"] = "auto"
    else:
        kwargs["device_map"] = device

    model = AutoModelForCausalLM.from_pretrained(model_path, **kwargs)
    model.eval()
    print("Model ready.\n")
    return model, tokenizer


def chat(model, tokenizer, system_prompt: str, max_new_tokens: int):
    history = []
    if system_prompt:
        history.append({"role": "system", "content": system_prompt})

    print("Type your question (Ctrl+C or 'exit' to quit).\n")
    while True:
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nBye.")
            break

        if user_input.lower() in {"exit", "quit"}:
            print("Bye.")
            break
        if not user_input:
            continue

        history.append({"role": "user", "content": user_input})

        text = tokenizer.apply_chat_template(
            history,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = tokenizer(text, return_tensors="pt").to(model.device)

        with torch.inference_mode():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
            )

        new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
        reply = tokenizer.decode(new_tokens, skip_special_tokens=True)
        print(f"\nModel: {reply}\n")

        history.append({"role": "assistant", "content": reply})


def main():
    parser = argparse.ArgumentParser(description="Chat with the compressed Qwen model.")
    parser.add_argument("--model", default=MODEL_PATH, help="Path to model directory")
    parser.add_argument("--4bit", dest="load_in_4bit", action="store_true",
                        help="Load in 4-bit via bitsandbytes (saves VRAM)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                        help="Device (ignored when --4bit is set)")
    parser.add_argument("--max-new-tokens", type=int, default=8192)
    parser.add_argument("--system", default="", help="Optional system prompt")
    args = parser.parse_args()

    model, tokenizer = load_model(args.model, args.load_in_4bit, args.device)
    chat(model, tokenizer, args.system, args.max_new_tokens)


if __name__ == "__main__":
    main()
