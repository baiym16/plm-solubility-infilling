# plm-solubility-infilling

**Two-stage protein language model (Flan-T5) adaptation for bidirectional solubility-guided enzyme sequence infilling, benchmarked against an autoregressive ProtGPT2 baseline.**

---

## Scientific Overview

Heterologous expression of industrial biocatalysts in *Escherichia coli* is frequently bottlenecked by poor soluble expression. This repository implements the sequence-modelling codebase developed during a Tsinghua University biocatalysis collaboration to redesign the solubility of an *(R)*-selective transaminase (**RbTA**) using natural high-solubility molecular chaperone corpora.

### 1. High-Solubility Training Corpus
- Curated from public **NCBI Identical Protein Groups (IPG)** (~793,000 molecular chaperone sequences plus 7,854 archaeal chaperones) to capture amino-acid composition and local motif patterns associated with high soluble expression in prokaryotic hosts.
- Raw multi-gigabyte FASTA files and unpublished collaborator enzyme homologue files are excluded from version control; see [Data Preparation](#data-preparation) below.
- `src/data_utils.py` performs exact-sequence deduplication **prior to** train/validation splitting to avoid sequence data leakage across overlapping NCBI subsets.

### 2. Architectural Choice: Autoregressive ProtGPT2 vs. Bidirectional T5 Infilling
- **Autoregressive baseline (`src/train_protgpt2.py`)**: Explored fine-tuning `nferruz/ProtGPT2` on the chaperone corpus followed by target-family adaptation. Unidirectional left-to-right decoding proved ill-suited to targeted solubility redesign of a specific enzyme scaffold.
- **Two-stage T5 bidirectional infilling (`src/train_t5_infilling.py`)**: Adapted `google/flan-t5-base` across two stages on 4× NVIDIA H800 GPUs:
  1. **Stage 1 (Solubility prior pretraining)**: Learns soluble-sequence generation from an empty prompt (`<|endoftext|>`) on the molecular chaperone corpus.
  2. **Stage 2 (Bidirectional masked infilling)**: Recovers masked residue spans (`--mask-mode span`) or 15% randomly masked residues (`--mask-mode random --mask-ratio 0.15`) conditioned on bilateral sequence context.

### 3. Computational & Experimental Findings
- **In silico screening**: Quantitative solubility evaluation with **Protein-Sol** showed that three selected T5 variants achieved substantially higher predicted solubility (**0.469–0.595**, exceeding the *E. coli* population average of 0.45) than wild-type RbTA (**0.334**), while maintaining close predicted backbone alignment (**RMSD 0.48–0.74 Å**).
- **Wet-lab validation & mechanistic takeaway**: In wet-lab expression and activity assays, the sequence-only variants did not retain transaminase catalytic activity—demonstrating that global backbone preservation and elevated sequence-based solubility alone are insufficient without explicit catalytic-site and fine structural constraints. This finding directly motivated subsequent work on structure-conditioned functional protein and antibody design models.

---

## Repository Layout

```text
plm-solubility-infilling/
├── src/
│   ├── data_utils.py           # FASTA/TXT loading, leakage-free split, span & random masking
│   ├── train_t5_infilling.py   # Two-stage Flan-T5 pretraining and bidirectional infilling
│   └── train_protgpt2.py       # Autoregressive ProtGPT2 baseline fine-tuning & sampling
├── scripts/
│   └── run_slurm.sh            # Multi-GPU SLURM launch template
├── tests/
│   └── test_data_utils.py      # Unit tests for loading, leakage-free splitting & masking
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

### Data Preparation

Download molecular chaperone protein sequences from NCBI Identical Protein Groups (e.g., querying `"molecular chaperone"` and archaeal chaperone subsets) in FASTA or one-sequence-per-line TXT format into `data/`.

### Training Examples

```bash
# Two-stage Flan-T5 bidirectional infilling (15% random masking)
python3 -m src.train_t5_infilling \
  --model-name google/flan-t5-base \
  --data-files data/molecular_chaperone_all.fasta data/molecular_chaperone_archaea.fasta \
  --output-dir outputs/t5_solubility \
  --stage both \
  --mask-mode random \
  --mask-ratio 0.15

# Autoregressive ProtGPT2 baseline (Stage 1: chaperone adaptation)
python3 -m src.train_protgpt2 \
  --mode chaperone \
  --model-name nferruz/ProtGPT2 \
  --data-files data/molecular_chaperone_all.fasta \
  --output-dir outputs/protgpt2_stage1 \
  --epochs 5 --lrs 1e-4
```

---

## License

MIT License — see [LICENSE](LICENSE).
