"""Interactive command-line demo for the instruction-tuned Verilog model."""

from __future__ import annotations

import argparse
from pathlib import Path

from sft_train import format_prompt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("artifacts/sft/final"))
    parser.add_argument("--tokenizer", type=Path, default=Path("artifacts/tokenizer"))
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    import torch
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast, TextStreamer

    if not args.model.exists():
        raise FileNotFoundError(f"Model not found: {args.model}")
    tokenizer_source = args.tokenizer if args.tokenizer.exists() else args.model
    tokenizer = GPT2TokenizerFast.from_pretrained(str(tokenizer_source))
    tokenizer.pad_token = "<|padding|>"
    tokenizer.eos_token = "<|endoftext|>"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GPT2LMHeadModel.from_pretrained(str(args.model)).to(device).eval()
    streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    print(f"Model loaded on {device}. Enter an instruction or 'quit'.")

    while True:
        instruction = input("\n[User] ").strip()
        if instruction.lower() in {"quit", "exit"}:
            break
        if not instruction:
            continue
        inputs = tokenizer(format_prompt(instruction), return_tensors="pt").to(device)
        print("[Model] ", end="", flush=True)
        with torch.inference_mode():
            model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=args.temperature > 0,
                temperature=max(args.temperature, 1e-5),
                top_p=args.top_p,
                repetition_penalty=1.1,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                streamer=streamer,
            )


if __name__ == "__main__":
    main()
