"""Unit tests for sequence loading, leakage-free splitting, and bidirectional masking."""
from __future__ import annotations

import pathlib
import random
import tempfile
import unittest

from src.data_utils import (
    deduplicate_and_split,
    load_sequences,
    mask_random_ratio,
    mask_span_sequence,
)


class TestDataUtils(unittest.TestCase):
    def test_load_fasta_and_txt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            fasta = root / "sample.fasta"
            fasta.write_text(">seq1\n" + "ACDEF" * 10 + "\n>short\nACD\n", encoding="utf-8")
            txt = root / "sample.txt"
            txt.write_text("GHIKL" * 10 + "\nSHORT\n", encoding="utf-8")

            loaded = load_sequences([fasta, txt], min_length=30, max_length=100)
            self.assertEqual(len(loaded), 2)
            self.assertEqual(loaded[0], "ACDEF" * 10)
            self.assertEqual(loaded[1], "GHIKL" * 10)

    def test_deduplicate_prevents_train_val_leakage(self) -> None:
        raw = [f"ACDEFGHIKLMNPQRSTVWY{i:02d}" for i in range(10)]
        duplicated = raw + raw[:5]  # simulate overlapping NCBI subsets
        train, val = deduplicate_and_split(duplicated, train_ratio=0.8, seed=42)
        self.assertEqual(len(train) + len(val), 10)
        self.assertEqual(set(train) & set(val), set())

    def test_span_and_random_masking(self) -> None:
        seq = "ACDEFGHIKLMNPQRSTVWY" * 5  # 100 aa
        rng = random.Random(7)
        masked_rand = mask_random_ratio(seq, mask_ratio=0.15, rng=rng)
        self.assertEqual(masked_rand.count("<mask>"), 15)

        masked_span = mask_span_sequence(seq, n_spans=5, max_span_len=4, rng=random.Random(7))
        self.assertGreaterEqual(masked_span.count("<mask>"), 5)
        self.assertNotEqual(masked_span, seq)


if __name__ == "__main__":
    unittest.main()
