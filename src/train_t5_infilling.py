#!/usr/bin/env python3
"""Two-stage Flan-T5 adaptation for bidirectional protein sequence infilling.

Stage 1 (Solubility prior pretraining):
    Trains an encoder-decoder T5 model to generate high-solubility molecular
    chaperone sequences conditioned on an empty prompt (`<|endoftext|>`),
    encouraging the decoder to learn amino-acid composition and local motif
    preferences associated with soluble expression.

Stage 2 (Bidirectional sequence infilling):
    Adapts the model to reconstruct masked residues conditioned on bilateral
    sequence context, supporting either contiguous span masking (`--mask-mode span`)
    or uniform residue masking (`--mask-mode random --mask-ratio 0.15`).

Implementation notes:
- Registers `<mask>` and `<|endoftext|>` explicitly as atomic special tokens and
  resizes model token embeddings so SentencePiece does not fragment them into
  multiple subwords.
- Defaults to `max_length=1024` (covering >99% of chaperone sequences; p95=638 aa,
  p99=857 aa) to prevent silent C-terminal truncation.
- Uses conservative AdamW defaults (`pretrain_lr=3e-4`, warmup, gradient clipping)
  and supports `--optim adafactor` for T5-native optimisation.
"""
from __future__ import annotations

import argparse
import pathlib
import random

import torch
from torch.utils.data import Dataset
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, Trainer, TrainingArguments

from src.data_utils import deduplicate_and_split, load_sequences, mask_random_ratio, mask_span_sequence


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def register_special_tokens(
    tokenizer,
    model,
    special_tokens: tuple[str, ...] = ("<mask>", "<|endoftext|>"),
) -> int:
    """Register custom sentinel/prompt tokens as atomic vocabulary entries and resize embeddings."""
    existing = set(tokenizer.get_vocab().keys()) | set(tokenizer.all_special_tokens)
    missing = [tok for tok in special_tokens if tok not in existing]
    if not missing:
        return 0
    added = tokenizer.add_special_tokens({"additional_special_tokens": missing})
    if added > 0:
        model.resize_token_embeddings(len(tokenizer))
    return added


class EmptyPromptPretrainDataset(Dataset):
    """Stage 1 dataset mapping an empty prompt to target soluble protein sequences."""

    def __init__(self, sequences: list[str], tokenizer, max_length: int = 1024) -> None:
        self.sequences = sequences
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        seq = self.sequences[idx]
        inputs = self.tokenizer(
            "<|endoftext|>",
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
        )
        labels = self.tokenizer(
            seq,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
        )
        label_ids = labels["input_ids"].flatten()
        label_ids[label_ids == self.tokenizer.pad_token_id] = -100
        return {
            "input_ids": inputs["input_ids"].flatten(),
            "attention_mask": inputs["attention_mask"].flatten(),
            "labels": label_ids,
        }


class MaskedInfillingDataset(Dataset):
    """Stage 2 dataset mapping masked sequences to unmasked full sequences."""

    def __init__(
        self,
        sequences: list[str],
        tokenizer,
        *,
        mask_mode: str = "random",
        mask_ratio: float = 0.15,
        n_spans: int = 20,
        max_span_len: int = 5,
        mask_token: str = "<mask>",
        max_length: int = 1024,
        prefix: str = "<|endoftext|>",
    ) -> None:
        self.sequences = sequences
        self.tokenizer = tokenizer
        self.mask_mode = mask_mode
        self.mask_ratio = mask_ratio
        self.n_spans = n_spans
        self.max_span_len = max_span_len
        self.mask_token = mask_token
        self.max_length = max_length
        self.prefix = prefix

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        seq = self.sequences[idx]
        if self.mask_mode == "span":
            masked = mask_span_sequence(
                seq,
                n_spans=self.n_spans,
                max_span_len=self.max_span_len,
                mask_token=self.mask_token,
            )
        else:
            masked = mask_random_ratio(seq, mask_ratio=self.mask_ratio, mask_token=self.mask_token)

        inputs = self.tokenizer(
            f"{self.prefix}{masked}",
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
        )
        labels = self.tokenizer(
            f"{self.prefix}{seq}",
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
        )
        label_ids = labels["input_ids"].flatten()
        label_ids[label_ids == self.tokenizer.pad_token_id] = -100
        return {
            "input_ids": inputs["input_ids"].flatten(),
            "attention_mask": inputs["attention_mask"].flatten(),
            "labels": label_ids,
        }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Two-stage T5 adaptation for soluble protein sequence infilling.")
    parser.add_argument("--model-name", default="google/flan-t5-base", help="Base HuggingFace checkpoint or local path.")
    parser.add_argument("--data-files", nargs="+", type=pathlib.Path, required=True, help="Input FASTA/TXT corpus files.")
    parser.add_argument("--output-dir", type=pathlib.Path, default=pathlib.Path("outputs/t5_infilling"))
    parser.add_argument("--stage", choices=("both", "pretrain", "infill"), default="both")
    parser.add_argument("--mask-mode", choices=("span", "random"), default="random")
    parser.add_argument("--mask-ratio", type=float, default=0.15)
    parser.add_argument("--mask-token", default="<mask>", help="Atomic mask token (registered if absent from vocab).")
    parser.add_argument("--n-spans", type=int, default=20)
    parser.add_argument("--max-span-len", type=int, default=5)
    parser.add_argument("--max-seq-length", type=int, default=1024, help="Maximum amino-acid sequence length kept.")
    parser.add_argument("--max-length", type=int, default=1024, help="Maximum tokenised sequence length.")
    parser.add_argument("--pretrain-epochs", type=int, default=15)
    parser.add_argument("--infill-epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--optim", choices=("adamw_torch", "adafactor"), default="adamw_torch")
    parser.add_argument("--pretrain-lr", type=float, default=3e-4, help="Stage 1 LR (3e-4 for AdamW; up to 1e-3 for Adafactor).")
    parser.add_argument("--infill-lr", type=float, default=1e-4)
    parser.add_argument("--train-ratio", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    seed_everything(args.seed)

    sequences = load_sequences(args.data_files, max_length=args.max_seq_length)
    train_seqs, val_seqs = deduplicate_and_split(sequences, train_ratio=args.train_ratio, seed=args.seed)
    print(f"Loaded {len(train_seqs)} train / {len(val_seqs)} validation unique sequences")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model_name)
    added = register_special_tokens(tokenizer, model, special_tokens=(args.mask_token, "<|endoftext|>"))
    if added:
        print(f"Registered {added} special token(s) and resized embeddings to {len(tokenizer)}")

    if args.stage in ("both", "pretrain"):
        stage1_dir = args.output_dir / "stage1_pretrain"
        train_ds = EmptyPromptPretrainDataset(train_seqs, tokenizer, max_length=args.max_length)
        val_ds = EmptyPromptPretrainDataset(val_seqs, tokenizer, max_length=args.max_length)
        trainer1 = Trainer(
            model=model,
            args=TrainingArguments(
                output_dir=str(stage1_dir),
                num_train_epochs=args.pretrain_epochs,
                per_device_train_batch_size=args.batch_size,
                per_device_eval_batch_size=args.batch_size,
                eval_strategy="epoch",
                save_steps=10000,
                save_total_limit=2,
                optim=args.optim,
                learning_rate=args.pretrain_lr,
                weight_decay=0.01,
                warmup_ratio=0.05,
                max_grad_norm=1.0,
                seed=args.seed,
            ),
            train_dataset=train_ds,
            eval_dataset=val_ds,
        )
        trainer1.train()
        trainer1.save_model(str(stage1_dir))
        tokenizer.save_pretrained(str(stage1_dir))

    if args.stage in ("both", "infill"):
        stage2_dir = args.output_dir / "stage2_infill"
        train_ds = MaskedInfillingDataset(
            train_seqs,
            tokenizer,
            mask_mode=args.mask_mode,
            mask_ratio=args.mask_ratio,
            n_spans=args.n_spans,
            max_span_len=args.max_span_len,
            mask_token=args.mask_token,
            max_length=args.max_length,
        )
        val_ds = MaskedInfillingDataset(
            val_seqs,
            tokenizer,
            mask_mode=args.mask_mode,
            mask_ratio=args.mask_ratio,
            n_spans=args.n_spans,
            max_span_len=args.max_span_len,
            mask_token=args.mask_token,
            max_length=args.max_length,
        )
        trainer2 = Trainer(
            model=model,
            args=TrainingArguments(
                output_dir=str(stage2_dir),
                num_train_epochs=args.infill_epochs,
                per_device_train_batch_size=args.batch_size,
                per_device_eval_batch_size=args.batch_size,
                eval_strategy="epoch",
                save_steps=10000,
                save_total_limit=2,
                optim=args.optim,
                learning_rate=args.infill_lr,
                weight_decay=0.01,
                warmup_ratio=0.05,
                max_grad_norm=1.0,
                logging_steps=1000,
                seed=args.seed,
            ),
            train_dataset=train_ds,
            eval_dataset=val_ds,
        )
        trainer2.train()
        trainer2.save_model(str(stage2_dir))
        tokenizer.save_pretrained(str(stage2_dir))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
