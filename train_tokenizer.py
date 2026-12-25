"""Train a byte-level BPE tokenizer for Verilog source code."""

from __future__ import annotations

import argparse
from pathlib import Path

SPECIAL_TOKENS = ["<|endoftext|>", "<|padding|>"]


def train_tokenizer(
    corpus_file: Path,
    save_dir: Path,
    *,
    vocab_size: int = 32_000,
    min_frequency: int = 2,
) -> None:
    from tokenizers import ByteLevelBPETokenizer
    from transformers import GPT2TokenizerFast

    if not corpus_file.exists():
        raise FileNotFoundError(f"Tokenizer corpus not found: {corpus_file}")

    save_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = ByteLevelBPETokenizer()
    tokenizer.train(
        files=[str(corpus_file)],
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=SPECIAL_TOKENS,
    )
    tokenizer.save_model(str(save_dir))

    fast_tokenizer = GPT2TokenizerFast.from_pretrained(str(save_dir))
    fast_tokenizer.pad_token = "<|padding|>"
    fast_tokenizer.eos_token = "<|endoftext|>"
    fast_tokenizer.bos_token = fast_tokenizer.eos_token
    fast_tokenizer.save_pretrained(str(save_dir))

    print(f"Tokenizer saved to {save_dir} (vocab={len(fast_tokenizer):,}).")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--corpus",
        type=Path,
        default=Path("data/processed/verilog_corpus.txt"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/tokenizer"))
    parser.add_argument("--vocab-size", type=int, default=32_000)
    parser.add_argument("--min-frequency", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_tokenizer(
        args.corpus,
        args.output_dir,
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
    )


if __name__ == "__main__":
    main()
