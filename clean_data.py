"""Clean a JSONL Verilog corpus and build tokenizer/pre-training datasets."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

DEFAULT_BLACKLIST = (
    "sky130",
    "tsmc",
    "smic",
    "umc",
    "gf180",
    "dffe",
    "dff",
    "lut4",
    "lut6",
    "ibuf",
    "obuf",
    "bufg",
    "vivado",
    "quartus",
    "qsys",
    "nios",
    "timescale",
    "specify",
    "endspecify",
    "primitive",
)
EOS_TOKEN = "<|endoftext|>"


def clean_code(
    code: str,
    *,
    min_length: int = 50,
    max_length: int = 10_000,
    blacklist: Iterable[str] = DEFAULT_BLACKLIST,
) -> str | None:
    """Return normalized Verilog code or ``None`` when it fails quality filters."""
    if not isinstance(code, str):
        return None

    code = code.replace("\r\n", "\n").replace("\r", "\n")
    if not min_length <= len(code) <= max_length:
        return None

    code_lower = code.lower()
    if any(term.lower() in code_lower for term in blacklist):
        return None

    # A common netlist artefact: very many comma-separated cells and almost no
    # statements. This is intentionally conservative and configurable in code.
    if code.count(",") > 50 and code.count(";") < 5:
        return None

    code = re.sub(
        r"//\s*Copyright[\s\S]*?\n\s*\n",
        "",
        code,
        flags=re.IGNORECASE,
    )
    code = code.replace("\t", "    ")
    code = re.sub(r"\n{3,}", "\n\n", code)
    code = re.sub(r"[^\x00-\x7F]+", "", code)
    code = code.strip()
    return code or None


def process_data(
    input_file: Path,
    tokenizer_corpus_file: Path,
    final_train_file: Path,
    *,
    target_count: int = 60_000,
    text_field: str = "text",
) -> Counter:
    """Process ``input_file`` and return auditable cleaning statistics."""
    tokenizer_corpus_file.parent.mkdir(parents=True, exist_ok=True)
    final_train_file.parent.mkdir(parents=True, exist_ok=True)

    stats: Counter = Counter()
    with (
        input_file.open("r", encoding="utf-8") as source,
        tokenizer_corpus_file.open("w", encoding="utf-8", newline="\n") as corpus,
        final_train_file.open("w", encoding="utf-8", newline="") as train_csv,
    ):
        writer = csv.DictWriter(train_csv, fieldnames=["content"])
        writer.writeheader()

        for line_number, line in enumerate(source, start=1):
            if stats["accepted"] >= target_count:
                break
            stats["seen"] += 1

            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                stats["invalid_json"] += 1
                continue

            cleaned = clean_code(record.get(text_field, ""))
            if cleaned is None:
                stats["filtered"] += 1
                continue

            final_text = f"{cleaned}\n{EOS_TOKEN}\n"
            corpus.write(final_text)
            writer.writerow({"content": final_text})
            stats["accepted"] += 1

            if stats["accepted"] % 5_000 == 0:
                print(f"Accepted {stats['accepted']:,} samples (line {line_number:,}).")

    return stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/raw/verilog.jsonl"))
    parser.add_argument(
        "--tokenizer-corpus",
        type=Path,
        default=Path("data/processed/verilog_corpus.txt"),
    )
    parser.add_argument(
        "--train-csv",
        type=Path,
        default=Path("data/processed/pretrain.csv"),
    )
    parser.add_argument("--target-count", type=int, default=60_000)
    parser.add_argument("--text-field", default="text")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.input.exists():
        raise FileNotFoundError(f"Input dataset not found: {args.input}")

    stats = process_data(
        args.input,
        args.tokenizer_corpus,
        args.train_csv,
        target_count=args.target_count,
        text_field=args.text_field,
    )
    print("Cleaning complete:", dict(stats))
    print(f"Tokenizer corpus: {args.tokenizer_corpus}")
    print(f"Pre-training CSV: {args.train_csv}")


if __name__ == "__main__":
    main()
