"""Sequence corpus utilities, leakage-free splitting, and residue masking for T5 infilling."""
from __future__ import annotations

import pathlib
import random
from collections.abc import Iterable

CANONICAL_AA = frozenset("ACDEFGHIKLMNPQRSTVWY")


def load_sequences(paths: Iterable[pathlib.Path], *, min_length: int = 30, max_length: int = 1024) -> list[str]:
    """Load protein sequences from plain-text (one per line) or FASTA files."""
    sequences: list[str] = []
    for path in paths:
        lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
        if any(line.startswith(">") for line in lines[:5]):
            buf: list[str] = []
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                if line.startswith(">"):
                    if buf:
                        seq = "".join(buf).upper()
                        if min_length <= len(seq) <= max_length:
                            sequences.append(seq)
                        buf = []
                else:
                    buf.append(line)
            if buf:
                seq = "".join(buf).upper()
                if min_length <= len(seq) <= max_length:
                    sequences.append(seq)
        else:
            for line in lines:
                seq = line.strip().upper()
                if min_length <= len(seq) <= max_length:
                    sequences.append(seq)
    return sequences


def deduplicate_and_split(
    sequences: Iterable[str],
    *,
    train_ratio: float = 0.8,
    seed: int = 42,
) -> tuple[list[str], list[str]]:
    """Deduplicate exact sequences before splitting to prevent train/validation leakage."""
    if not 0.0 < train_ratio < 1.0:
        raise ValueError(f"train_ratio must be in (0, 1), got {train_ratio}")
    unique = list(dict.fromkeys(seq.strip().upper() for seq in sequences if seq.strip()))
    rng = random.Random(seed)
    rng.shuffle(unique)
    split_idx = max(1, int(len(unique) * train_ratio))
    if split_idx >= len(unique) and len(unique) > 1:
        split_idx = len(unique) - 1
    return unique[:split_idx], unique[split_idx:]


def mask_span_sequence(
    sequence: str,
    *,
    n_spans: int = 20,
    max_span_len: int = 5,
    mask_token: str = "<mask>",
    rng: random.Random | None = None,
) -> str:
    """Replace random contiguous residue spans with `mask_token` for bidirectional infilling."""
    if not sequence:
        return sequence
    gen = rng if rng is not None else random.Random()
    chars = list(sequence)
    upper = max(1, min(max_span_len, max(1, len(chars) // max(1, n_spans))))
    for _ in range(n_spans):
        span_len = gen.randint(1, upper)
        if span_len >= len(chars):
            start = 0
            span_len = len(chars)
        else:
            start = gen.randint(0, len(chars) - span_len)
        for pos in range(start, start + span_len):
            chars[pos] = mask_token
    return "".join(chars)


def mask_random_ratio(
    sequence: str,
    *,
    mask_ratio: float = 0.15,
    mask_token: str = "<mask>",
    rng: random.Random | None = None,
) -> str:
    """Randomly mask a fixed fraction of individual residues without replacement."""
    if not 0.0 <= mask_ratio <= 1.0:
        raise ValueError(f"mask_ratio must be in [0, 1], got {mask_ratio}")
    if not sequence or mask_ratio == 0.0:
        return sequence
    gen = rng if rng is not None else random.Random()
    chars = list(sequence)
    n_mask = int(len(chars) * mask_ratio)
    if n_mask == 0:
        return sequence
    for idx in gen.sample(range(len(chars)), n_mask):
        chars[idx] = mask_token
    return "".join(chars)


def format_protgpt2_sequence(sequence: str, *, line_width: int = 60) -> str:
    """Format an amino-acid sequence in ProtGPT2's native 60-aa line-wrapped FASTA style."""
    clean = "".join(sequence.split()).upper()
    wrapped = "\n".join(clean[i : i + line_width] for i in range(0, len(clean), line_width))
    return f"<|endoftext|>\n{wrapped}\n<|endoftext|>"

