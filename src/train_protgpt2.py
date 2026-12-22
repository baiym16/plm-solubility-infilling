#!/usr/bin/env python3
"""Autoregressive ProtGPT2 baseline for solubility-corpus and target-family fine-tuning.

Provides the two-stage causal language modelling baseline evaluated alongside
bidirectional T5 infilling:
- Stage 1 (`--mode chaperone`): Fine-tune `nferruz/ProtGPT2` on a deduplicated
  high-solubility molecular chaperone corpus.
- Stage 2 (`--mode target`): Further adapt on a target enzyme family across a
  hyperparameter grid of epochs and learning rates and sample candidate sequences.

Implementation notes:
- Formats sequences in ProtGPT2's native 60-aa FASTA line-wrapped convention
  (`<|endoftext|>\\n...\\n<|endoftext|>`) to preserve pretraining BPE tokenisation.
- Defaults to conservative full-fine-tuning learning rates (`2e-5`) with warmup
  and gradient clipping to mitigate catastrophic forgetting on the 738M-parameter model.
"""
from __future__ import annotations

import argparse
import pathlib
import random

import torch
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

from src.data_utils import deduplicate_and_split, format_protgpt2_sequence, load_sequences


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class CausalSequenceDataset(Dataset):
    """Causal LM dataset using ProtGPT2's native 60-aa line-wrapped FASTA formatting."""

    def __init__(self, sequences: list[str], tokenizer, max_length: int = 1024, line_width: int = 60) -> None:
        self.sequences = sequences
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.line_width = line_width

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        formatted = format_protgpt2_sequence(self.sequences[idx], line_width=self.line_width)
        encoded = self.tokenizer(
            formatted,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        return {
            "input_ids": encoded["input_ids"].flatten(),
            "attention_mask": encoded["attention_mask"].flatten(),
        }


def generate_sequences(
    model_dir: pathlib.Path,
    tokenizer_name: str,
    *,
    num_sequences: int = 20,
    min_length: int = 60,
    max_length: int = 100,
    top_k: int = 10,
) -> list[str]:
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, padding_side="left")
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(str(model_dir))
    inputs = tokenizer("<|endoftext|>\n", return_tensors="pt", padding=True)
    outputs = model.generate(
        **inputs,
        pad_token_id=tokenizer.pad_token_id,
        min_length=min_length,
        max_length=max_length,
        do_sample=True,
        top_k=top_k,
        repetition_penalty=1.2,
        num_return_sequences=num_sequences,
        eos_token_id=tokenizer.eos_token_id,
    )
    decoded = tokenizer.batch_decode(outputs, skip_special_tokens=True)
    return ["".join(seq.split()) for seq in decoded]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ProtGPT2 autoregressive fine-tuning baseline.")
    parser.add_argument("--mode", choices=("chaperone", "target"), required=True)
    parser.add_argument("--model-name", default="nferruz/ProtGPT2", help="Base checkpoint or Stage 1 directory.")
    parser.add_argument("--tokenizer-name", default="nferruz/ProtGPT2")
    parser.add_argument("--data-files", nargs="+", type=pathlib.Path, required=True)
    parser.add_argument("--output-dir", type=pathlib.Path, default=pathlib.Path("outputs/protgpt2"))
    parser.add_argument("--epochs", nargs="+", type=int, default=[5])
    parser.add_argument("--lrs", nargs="+", type=float, default=[2e-5], help="Learning rate(s); default 2e-5 for 738M full fine-tuning.")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--train-ratio", type=float, default=0.9)
    parser.add_argument("--sample-count", type=int, default=20, help="Number of sequences to sample in target mode.")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    seed_everything(args.seed)

    sequences = load_sequences(args.data_files)
    train_seqs, val_seqs = deduplicate_and_split(sequences, train_ratio=args.train_ratio, seed=args.seed)
    print(f"[{args.mode}] {len(train_seqs)} train / {len(val_seqs)} validation unique sequences")

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_name, padding_side="left")
    tokenizer.pad_token = tokenizer.eos_token
    train_ds = CausalSequenceDataset(train_seqs, tokenizer)
    val_ds = CausalSequenceDataset(val_seqs, tokenizer)
    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    for epochs in args.epochs:
        for lr in args.lrs:
            run_dir = args.output_dir / f"ep{epochs}_lr{lr:g}"
            model = AutoModelForCausalLM.from_pretrained(args.model_name)
            trainer = Trainer(
                model=model,
                args=TrainingArguments(
                    output_dir=str(run_dir),
                    overwrite_output_dir=True,
                    num_train_epochs=epochs,
                    per_device_train_batch_size=args.batch_size,
                    per_device_eval_batch_size=args.batch_size,
                    eval_strategy="epoch",
                    save_total_limit=2,
                    learning_rate=lr,
                    weight_decay=0.01,
                    warmup_ratio=0.05,
                    max_grad_norm=1.0,
                    seed=args.seed,
                ),
                data_collator=collator,
                train_dataset=train_ds,
                eval_dataset=val_ds,
            )
            trainer.train()
            trainer.save_model(str(run_dir))

            if args.mode == "target":
                samples = generate_sequences(run_dir, args.tokenizer_name, num_sequences=args.sample_count)
                sample_out = run_dir / "generated_samples.txt"
                sample_out.write_text("\n".join(samples) + "\n", encoding="utf-8")
                print(f"Sampled {len(samples)} sequences -> {sample_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
