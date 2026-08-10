"""Instruction-tune the pre-trained GPT-2 model for Verilog generation."""

from __future__ import annotations

import argparse
from pathlib import Path


def format_prompt(instruction: str) -> str:
    return f"<instruction>: {instruction.strip()}\n<output>:"


def tokenize_sft_batch(examples, tokenizer, max_length: int):
    """Tokenize samples and mask prompt tokens from the language-model loss."""
    input_ids_batch = []
    attention_masks = []
    labels_batch = []

    for instruction, output in zip(examples["instruction"], examples["output"]):
        prompt = format_prompt(instruction)
        full_text = f"{prompt}{output.strip()}{tokenizer.eos_token}"
        encoded = tokenizer(
            full_text,
            truncation=True,
            max_length=max_length,
            add_special_tokens=False,
        )
        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        labels = encoded["input_ids"].copy()
        prompt_length = min(len(prompt_ids), len(labels))
        labels[:prompt_length] = [-100] * prompt_length

        input_ids_batch.append(encoded["input_ids"])
        attention_masks.append(encoded["attention_mask"])
        labels_batch.append(labels)

    return {
        "input_ids": input_ids_batch,
        "attention_mask": attention_masks,
        "labels": labels_batch,
    }


def preprocess_logits_for_metrics(logits, _labels):
    if isinstance(logits, tuple):
        logits = logits[0]
    return logits.argmax(dim=-1)


def compute_metrics(eval_preds):
    """Compute next-token accuracy over answer tokens only."""
    import numpy as np

    predictions, labels = eval_preds
    if isinstance(predictions, tuple):
        predictions = predictions[0]

    shifted_predictions = predictions[:, :-1]
    shifted_labels = labels[:, 1:]
    mask = shifted_labels != -100
    if not np.any(mask):
        return {"answer_token_accuracy": 0.0}
    accuracy = (shifted_predictions[mask] == shifted_labels[mask]).mean()
    return {"answer_token_accuracy": float(accuracy)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, default=Path("artifacts/tokenizer"))
    parser.add_argument("--model", type=Path, default=Path("artifacts/pretrain/final"))
    parser.add_argument("--dataset", type=Path, default=Path("data/processed/sft.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/sft"))
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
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
        DataCollatorForSeq2Seq,
        GPT2LMHeadModel,
        GPT2TokenizerFast,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    from pre_train import precision_flags

    for label, path in (
        ("tokenizer", args.tokenizer),
        ("pre-trained model", args.model),
        ("SFT dataset", args.dataset),
    ):
        if not path.exists():
            raise FileNotFoundError(f"{label} not found: {path}")
    if not 0 < args.eval_ratio < 1:
        raise ValueError("--eval-ratio must be between 0 and 1.")

    set_seed(args.seed)
    tokenizer = GPT2TokenizerFast.from_pretrained(str(args.tokenizer))
    tokenizer.pad_token = "<|padding|>"
    tokenizer.eos_token = "<|endoftext|>"
    tokenizer.padding_side = "right"
    model = GPT2LMHeadModel.from_pretrained(str(args.model))
    model.config.use_cache = False
    model.gradient_checkpointing_enable()

    dataset = load_dataset("csv", data_files=str(args.dataset))["train"]
    required = {"instruction", "output"}
    if not required.issubset(dataset.column_names):
        raise ValueError(f"SFT CSV must contain columns: {sorted(required)}")
    if len(dataset) < 2:
        raise ValueError("At least two samples are required for a train/eval split.")

    tokenized = dataset.map(
        tokenize_sft_batch,
        batched=True,
        num_proc=args.num_proc,
        remove_columns=dataset.column_names,
        fn_kwargs={"tokenizer": tokenizer, "max_length": args.max_length},
        desc="Tokenizing instruction data",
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
    collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True,
        label_pad_token_id=-100,
        return_tensors="pt",
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=split["train"],
        eval_dataset=split["test"],
        data_collator=collator,
        tokenizer=tokenizer,
        preprocess_logits_for_metrics=preprocess_logits_for_metrics,
        compute_metrics=compute_metrics,
    )
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    final_dir = args.output_dir / "final"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    print(f"Instruction-tuned model saved to {final_dir}.")


if __name__ == "__main__":
    main()
