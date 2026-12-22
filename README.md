# plm-solubility-infilling

**Two-stage protein language model (Flan-T5) adaptation for bidirectional solubility-guided enzyme sequence infilling, ProtGPT2 baseline, and corpus composition-bias diagnostics.**

---

## Scientific Overview

Heterologous expression of industrial biocatalysts in *Escherichia coli* is frequently bottlenecked by poor soluble expression. This repository contains the refactored sequence-modelling codebase and dataset-audit diagnostics from a Tsinghua University biocatalysis collaboration on redesigning the solubility of an *(R)*-selective transaminase (**RbTA**) using natural high-solubility molecular chaperone corpora.

### 1. High-Solubility Proxy Corpus & Leakage Audit
- Retrieved from public **NCBI Identical Protein Groups (IPG)** (~1.92 million chaperone records, deduplicating to **1.24 million unique sequences**, including **6,001 unique archaeal chaperones** out of 7,854 raw entries), paired with the target transaminase RbTA and 233 non-redundant homologues clustered at 90% sequence identity (CD-HIT).
- Raw multi-gigabyte FASTA files and unpublished collaborator enzyme sequences are excluded from version control; see [Data Preparation](#data-preparation).
- `src/data_utils.py` performs exact-sequence deduplication prior to train/validation splitting (fixing exact overlap across nested NCBI subsets). For strict homology-level generalisation benchmarks, sequence-identity clustering (e.g. MMseqs2/CD-HIT at 30–50% identity) should be applied before splitting.

### 2. Two-Stage T5 Infilling & ProtGPT2 Baseline
- **Two-stage T5 bidirectional infilling (`src/train_t5_infilling.py`)**: Adapts `google/flan-t5-base` across two stages on 4× NVIDIA H800 GPUs:
  1. **Stage 1 (Solubility prior adaptation)**: Learns soluble-sequence generation from an empty prompt (`<|endoftext|>`) on the molecular chaperone corpus.
  2. **Stage 2 (Bidirectional masked infilling)**: Recovers masked residue spans (`--mask-mode span`) or 15% randomly masked residues (`--mask-mode random --mask-ratio 0.15`) conditioned on bilateral sequence context.
  - Explicitly registers `<mask>` and `<|endoftext|>` as atomic special tokens (resizing model embeddings) and defaults to `max_length=1024` (covering >99% of chaperone lengths; p95 = 638 aa, p99 = 857 aa) with conservative AdamW defaults (`pretrain_lr=3e-4`, warmup, gradient clipping; `--optim adafactor` also supported).
- **Autoregressive baseline (`src/train_protgpt2.py`)**: Fine-tunes `nferruz/ProtGPT2` using its native 60-aa FASTA line-wrapped formatting and conservative full-fine-tuning learning rates (`2e-5`). In the original exploratory runs, ProtGPT2 designs did not preserve the predicted fold of RbTA, motivating the move to bidirectional T5 infilling.

### 3. Design–Build–Test Closure & Failure-Mode Analysis (Predictor Gaming)
- **In silico screening & wet-lab testing**: Three selected T5 variants raised the **Protein-Sol** predicted solubility of RbTA from **0.334** to **0.469–0.595** (crossing the tool's *E. coli* population average of **0.45**) while preserving the predicted monomer backbone (**Cα RMSD 0.48–0.74 Å**), yet none retained transaminase activity in the collaborator's wet-lab assays.
- **Root-cause diagnosis (`src/analyze_corpus_bias.py`)**: Post-hoc corpus audit traced the predicted score increase to corpus-level composition shift rather than improved folding: relative to RbTA homologues, the deduplicated chaperone corpus is **3× depleted in tryptophan (0.60% vs. 1.80%)** and substantially more hydrophilic (**GRAVY −1.02 vs. −0.77**), which directly drives Protein-Sol's sequence-composition features while eroding the hydrophobic core and leaving the obligate homodimer interface and PLP-binding pocket unconstrained under sequence-only masking.

---

## Repository Layout

```text
plm-solubility-infilling/
├── src/
│   ├── data_utils.py           # FASTA/TXT loading, deduplicated split, masking & ProtGPT2 wrapping
│   ├── train_t5_infilling.py   # Two-stage Flan-T5 pretraining and bidirectional infilling
│   ├── train_protgpt2.py       # Autoregressive ProtGPT2 baseline fine-tuning & sampling
│   └── analyze_corpus_bias.py  # Duplication, length-quantile, GRAVY & AA composition-shift audit
├── scripts/
│   └── run_slurm.sh            # Multi-GPU SLURM launch template
├── tests/
│   └── test_data_utils.py      # Unit tests for loading, splitting, masking, wrapping & bias audit
├── requirements.txt
└── LICENSE
```

---

## Quick Start

### Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Run Unit Tests

```bash
python3 -m unittest discover -s tests -v
```

### Data Preparation & Corpus Audit

Download molecular chaperone protein sequences from NCBI Identical Protein Groups into `data/`, then audit duplication, sequence length quantiles, and composition bias before training:

```bash
python3 -m src.analyze_corpus_bias data/molecular_chaperone_all.fasta data/molecular_chaperone_archaea.fasta
```

### Training Examples

```bash
# Two-stage Flan-T5 bidirectional infilling (15% random masking, max_length=1024)
python3 -m src.train_t5_infilling \
  --model-name google/flan-t5-base \
  --data-files data/molecular_chaperone_all.fasta data/molecular_chaperone_archaea.fasta \
  --output-dir outputs/t5_solubility \
  --stage both \
  --mask-mode random \
  --mask-ratio 0.15 \
  --max-seq-length 1024 \
  --max-length 1024 \
  --pretrain-lr 3e-4 \
  --infill-lr 1e-4

# Autoregressive ProtGPT2 baseline (Stage 1: chaperone adaptation)
python3 -m src.train_protgpt2 \
  --mode chaperone \
  --model-name nferruz/ProtGPT2 \
  --data-files data/molecular_chaperone_all.fasta \
  --output-dir outputs/protgpt2_stage1 \
  --epochs 5 --lrs 2e-5
```

---

## License

MIT License — see [LICENSE](LICENSE).
