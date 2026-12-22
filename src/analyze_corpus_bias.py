#!/usr/bin/env python3
"""Diagnostic audit of sequence duplication, length distribution, and composition bias.

Quantifies corpus-level amino-acid shifts (e.g. tryptophan depletion, charge
enrichment, and Kyte–Doolittle GRAVY hydropathy) between high-solubility proxy
corpora (molecular chaperones) and target enzyme families. This diagnostic
exposes composition-driven predictor gaming under sequence-only solubility
models such as Protein-Sol.
"""
from __future__ import annotations

import argparse
import pathlib
import statistics
from collections.abc import Iterable

KYTE_DOOLITTLE = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5,
    "Q": -3.5, "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5,
    "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8, "P": -1.6,
    "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}
CANONICAL_AA = "ACDEFGHIKLMNPQRSTVWY"


def _percentile(sorted_vals: list[int], q: float) -> int:
    if not sorted_vals:
        return 0
    idx = min(len(sorted_vals) - 1, int(round(q * (len(sorted_vals) - 1))))
    return sorted_vals[idx]


def compute_corpus_stats(sequences: Iterable[str]) -> dict:
    """Compute exact duplication rate, length quantiles, GRAVY, net charge, and AA frequencies."""
    cleaned: list[str] = []
    for raw in sequences:
        seq = raw.strip()
        if seq.startswith("<|endoftext|>"):
            seq = seq[len("<|endoftext|>") :]
        seq = "".join(seq.split()).upper()
        if seq:
            cleaned.append(seq)

    unique = list(dict.fromkeys(cleaned))
    counts = {aa: 0 for aa in CANONICAL_AA}
    lengths: list[int] = []
    total_aa = 0
    for seq in unique:
        lengths.append(len(seq))
        for aa in seq:
            if aa in counts:
                counts[aa] += 1
                total_aa += 1

    lengths.sort()
    gravy = sum(KYTE_DOOLITTLE[aa] * cnt for aa, cnt in counts.items()) / max(1, total_aa)
    net_charge_per_1k = 1000.0 * (counts["K"] + counts["R"] - counts["E"] - counts["D"]) / max(1, total_aa)
    aa_pct = {aa: 100.0 * cnt / max(1, total_aa) for aa, cnt in counts.items()}

    return {
        "n_raw": len(cleaned),
        "n_unique": len(unique),
        "dup_rate": 1.0 - (len(unique) / max(1, len(cleaned))),
        "len_mean": statistics.mean(lengths) if lengths else 0.0,
        "len_median": statistics.median(lengths) if lengths else 0.0,
        "len_p90": _percentile(lengths, 0.90),
        "len_p95": _percentile(lengths, 0.95),
        "len_p99": _percentile(lengths, 0.99),
        "len_max": lengths[-1] if lengths else 0,
        "gravy": gravy,
        "net_charge_per_1k": net_charge_per_1k,
        "aa_pct": aa_pct,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit sequence duplication, lengths, and composition bias.")
    parser.add_argument("files", nargs="+", type=pathlib.Path, help="Input FASTA or one-sequence-per-line TXT files.")
    args = parser.parse_args(argv)

    from src.data_utils import load_sequences

    for path in args.files:
        seqs = load_sequences([path], min_length=1, max_length=100_000)
        st = compute_corpus_stats(seqs)
        print(
            f"{path.name}: raw={st['n_raw']:,} unique={st['n_unique']:,} "
            f"(dup={st['dup_rate']:.1%}) | len med={st['len_median']:.0f} p90={st['len_p90']} "
            f"p95={st['len_p95']} max={st['len_max']} | "
            f"W={st['aa_pct']['W']:.2f}% E={st['aa_pct']['E']:.2f}% K={st['aa_pct']['K']:.2f}% "
            f"net/1k={st['net_charge_per_1k']:.1f} GRAVY={st['gravy']:.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
