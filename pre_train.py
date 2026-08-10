"""Pre-train a GPT-2 language model on the cleaned Verilog corpus."""

from __future__ import annotations

import argparse
from pathlib import Path


def tokenize_batch(examples, tokenizer, max_length: int):
    return tokenizer(
        examples["content"],
        truncation=True,
        max_length=max_length,
    )


def precision_flags(torch, precision: str) -> tuple[bool, bool]:
    """Return ``(fp16, bf16)`` flags with a safe automatic default."""
    if precision == "fp32":
        return False, False
    if precision == "fp16":
        if not torch.cuda.is_available():
            raise RuntimeError("fp16 training requires a CUDA device.")
        return True, False
    if precision == "bf16":
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("bf16 training is not supported by this device.")
        return False, True
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return False, True
    if torch.cuda.is_available():
        return True, False
    return False, False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, default=Path("artifacts/tokenizer"))
    parser.add_argument("--dataset", type=Path, default=Path("data/processed/pretrain.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/pretrain"))
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--epochs", type=float, default=5.0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--eval-ratio", type=float, default=0.05)
    parser.add_argument("--num-proc", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--precision", choices=["auto", "fp32", "fp16", "bf16"], default="auto")
    parser.add_argument("--resume-from-checkpoint")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    import torch
    from datasets import load_dataset
    from transformers import (
        DataCollatorForLanguageModeling,
        GPT2Config,
        GPT2LMHeadModel,
        GPT2TokenizerFast,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    if not args.dataset.exists():
        raise FileNotFoundError(f"Pre-training dataset not found: {args.dataset}")
    if not args.tokenizer.exists():
        raise FileNotFoundError(f"Tokenizer not found: {args.tokenizer}")
    if not 0 < args.eval_ratio < 1:
        raise ValueError("--eval-ratio must be between 0 and 1.")

    set_seed(args.seed)
    tokenizer = GPT2TokenizerFast.from_pretrained(str(args.tokenizer))
    tokenizer.pad_token = "<|padding|>"
    tokenizer.eos_token = "<|endoftext|>"
    tokenizer.bos_token = tokenizer.eos_token

    config = GPT2Config(
        vocab_size=len(tokenizer),
        n_positions=args.max_length,
        n_ctx=args.max_length,
        n_embd=768,
        n_layer=12,
        n_head=12,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
        use_cache=False,
    )
    model = GPT2LMHeadModel(config)
    model.gradient_checkpointing_enable()
    print(f"Initialized GPT-2 with {model.num_parameters() / 1e6:.2f}M parameters.")

    dataset = load_dataset("csv", data_files=str(args.dataset))["train"]
    if len(dataset) < 2:
        raise ValueError("At least two samples are required for a train/eval split.")
    tokenized = dataset.map(
        tokenize_batch,
        batched=True,
        num_proc=args.num_proc,
        remove_columns=dataset.column_names,
        fn_kwargs={"tokenizer": tokenizer, "max_length": args.max_length},
        desc="Tokenizing Verilog",
    )
    split = tokenized.train_test_split(test_size=args.eval_ratio, seed=args.seed)
    fp16, bf16 = precision_flags(torch, args.precision)

    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        overwrite_output_dir=not bool(args.resume_from_checkpoint),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        fp16=fp16,
        bf16=bf16,
        logging_steps=50,
        save_strategy="epoch",
        eval_strategy="epoch",
        save_total_limit=2,
        report_to="none",
        seed=args.seed,
        data_seed=args.seed,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=split["train"],
        eval_dataset=split["test"],
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
    )
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    final_dir = args.output_dir / "final"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    print(f"Pre-trained model saved to {final_dir}.")


if __name__ == "__main__":
    main()
