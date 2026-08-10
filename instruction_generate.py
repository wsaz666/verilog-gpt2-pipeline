"""Create an instruction-tuning dataset from cleaned Verilog code."""

from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

SYSTEM_PROMPT = """You are a senior FPGA/ASIC design engineer.
Given a Verilog module, write one precise English implementation instruction.
Include the module name, input/output ports, and intended behavior.
Return only the instruction; do not repeat the source code."""


@dataclass(frozen=True)
class Sample:
    sample_id: str
    code: str


def make_sample_id(code: str) -> str:
    """Return a stable content ID used for deduplication and safe resume."""
    return hashlib.sha256(code.encode("utf-8")).hexdigest()


def load_samples(input_file: Path, target_count: int) -> list[Sample]:
    samples: list[Sample] = []
    seen: set[str] = set()
    with input_file.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        if not reader.fieldnames:
            raise ValueError(f"CSV has no header: {input_file}")
        content_field = "content" if "content" in reader.fieldnames else reader.fieldnames[0]

        for row in reader:
            code = (row.get(content_field) or "").replace("<|endoftext|>", "").strip()
            if not 20 < len(code) <= 6_000:
                continue
            sample_id = make_sample_id(code)
            if sample_id in seen:
                continue
            seen.add(sample_id)
            samples.append(Sample(sample_id=sample_id, code=code))
            if len(samples) >= target_count:
                break
    return samples


def load_processed_ids(output_file: Path) -> set[str]:
    """Load completed IDs; output order never affects resume correctness."""
    if not output_file.exists():
        return set()
    with output_file.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        if not reader.fieldnames or "sample_id" not in reader.fieldnames:
            raise ValueError(
                f"{output_file} uses the legacy format. Move it aside or add a sample_id column."
            )
        return {row["sample_id"] for row in reader if row.get("sample_id")}


async def generate_instruction(
    client,
    sample: Sample,
    *,
    model: str,
    semaphore: asyncio.Semaphore,
    retries: int,
) -> tuple[Sample, str | None, str | None]:
    async with semaphore:
        for attempt in range(retries + 1):
            try:
                response = await client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": f"Verilog:\n{sample.code}"},
                    ],
                    temperature=0.2,
                    max_tokens=240,
                )
                instruction = response.choices[0].message.content.strip()
                return sample, instruction, None
            except Exception as exc:  # noqa: BLE001 - providers expose different SDK errors.
                if attempt >= retries:
                    return sample, None, str(exc)
                await asyncio.sleep(2**attempt)
    return sample, None, "unreachable"


async def run_generation(args: argparse.Namespace) -> None:
    try:
        from openai import AsyncOpenAI
    except ImportError as exc:
        raise RuntimeError("Install project dependencies before generating data.") from exc

    api_key = os.getenv(args.api_key_env)
    if not api_key:
        raise RuntimeError(f"Set {args.api_key_env} before running this command.")
    if not args.input.exists():
        raise FileNotFoundError(f"Input dataset not found: {args.input}")

    samples = load_samples(args.input, args.target_count)
    processed_ids = load_processed_ids(args.output)
    pending = [sample for sample in samples if sample.sample_id not in processed_ids]
    print(
        f"Loaded {len(samples):,} unique samples; "
        f"{len(processed_ids):,} complete; {len(pending):,} pending."
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_header = not args.output.exists()
    client = AsyncOpenAI(api_key=api_key, base_url=args.base_url)
    semaphore = asyncio.Semaphore(args.concurrency)
    failures = 0

    with args.output.open("a", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(
            destination,
            fieldnames=["sample_id", "instruction", "output"],
        )
        if write_header:
            writer.writeheader()

        for offset in range(0, len(pending), args.batch_size):
            batch = pending[offset : offset + args.batch_size]
            results = await asyncio.gather(
                *[
                    generate_instruction(
                        client,
                        sample,
                        model=args.model,
                        semaphore=semaphore,
                        retries=args.retries,
                    )
                    for sample in batch
                ]
            )
            for sample, instruction, error in results:
                if instruction:
                    writer.writerow(
                        {
                            "sample_id": sample.sample_id,
                            "instruction": instruction,
                            "output": sample.code,
                        }
                    )
                else:
                    failures += 1
                    print(f"Generation failed for {sample.sample_id[:12]}: {error}")
            destination.flush()
            completed = min(offset + len(batch), len(pending))
            print(f"Processed {completed:,}/{len(pending):,} pending samples.")

    print(f"Dataset saved to {args.output}; failures={failures}.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/processed/pretrain.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/sft.csv"))
    parser.add_argument("--target-count", type=int, default=60_000)
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--concurrency", type=int, default=5)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument(
        "--base-url",
        default=os.getenv("LLM_BASE_URL", "https://api.siliconflow.cn/v1"),
    )
    parser.add_argument(
        "--model",
        default=os.getenv("LLM_MODEL", "Qwen/Qwen2.5-Coder-7B-Instruct"),
    )
    parser.add_argument("--api-key-env", default="LLM_API_KEY")
    return parser.parse_args()


def main() -> None:
    asyncio.run(run_generation(parse_args()))


if __name__ == "__main__":
    if os.name == "nt":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    main()
