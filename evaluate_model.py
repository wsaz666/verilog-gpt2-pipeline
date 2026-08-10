"""Generate Verilog on a held-out set and report reproducible quality metrics."""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from sft_train import format_prompt


def extract_verilog(text: str) -> str:
    """Extract a fenced Verilog block when present, otherwise return raw text."""
    match = re.search(r"```(?:systemverilog|verilog|sv)?\s*(.*?)```", text, flags=re.IGNORECASE | re.DOTALL)
    return (match.group(1) if match else text).replace("<|endoftext|>", "").strip()


def compile_verilog(code: str, timeout: int = 15) -> tuple[bool | None, str]:
    """Compile with Icarus Verilog; return ``None`` when it is unavailable."""
    compiler = shutil.which("iverilog")
    if compiler is None:
        return None, "iverilog not installed"
    with tempfile.TemporaryDirectory(prefix="verilog-eval-") as tmp:
        source = Path(tmp) / "candidate.sv"
        output = Path(tmp) / "candidate.out"
        source.write_text(code, encoding="utf-8")
        result = subprocess.run(
            [compiler, "-g2012", "-o", str(output), str(source)],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return result.returncode == 0, (result.stderr or result.stdout).strip()


def load_evaluation_rows(path: Path, limit: int | None) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        if not reader.fieldnames or "instruction" not in reader.fieldnames:
            raise ValueError("Evaluation CSV must contain an instruction column.")
        rows = [dict(row) for row in reader if row.get("instruction")]
    return rows[:limit] if limit else rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("artifacts/sft/final"))
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("reports/evaluation.json"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    import torch
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast

    rows = load_evaluation_rows(args.dataset, args.limit)
    if not rows:
        raise ValueError("Evaluation dataset is empty.")

    tokenizer = GPT2TokenizerFast.from_pretrained(str(args.model))
    tokenizer.pad_token = "<|padding|>"
    tokenizer.eos_token = "<|endoftext|>"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GPT2LMHeadModel.from_pretrained(str(args.model)).to(device).eval()

    predictions = []
    compile_results: list[bool] = []
    references: list[str] = []
    hypotheses: list[str] = []
    for index, row in enumerate(rows, start=1):
        prompt = format_prompt(row["instruction"])
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        with torch.inference_mode():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        generated_ids = output_ids[0, inputs.input_ids.shape[1] :]
        code = extract_verilog(tokenizer.decode(generated_ids, skip_special_tokens=True))
        compiled, compiler_message = compile_verilog(code)
        if compiled is not None:
            compile_results.append(compiled)
        reference = (row.get("output") or "").strip()
        if reference:
            references.append(reference)
            hypotheses.append(code)
        predictions.append(
            {
                "instruction": row["instruction"],
                "prediction": code,
                "reference": reference or None,
                "compiled": compiled,
                "compiler_message": compiler_message,
            }
        )
        print(f"Evaluated {index}/{len(rows)}")

    metrics: dict[str, float | int | None] = {
        "samples": len(predictions),
        "compile_rate": (
            sum(compile_results) / len(compile_results) if compile_results else None
        ),
    }
    if references:
        import sacrebleu

        metrics["bleu"] = sacrebleu.corpus_bleu(hypotheses, [references]).score

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps({"metrics": metrics, "predictions": predictions}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"Detailed report saved to {args.output}.")


if __name__ == "__main__":
    main()
