#!/usr/bin/env bash
#SBATCH --job-name=plm-solubility
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --gres=gpu:4
#SBATCH --time=24:00:00

set -euo pipefail

# Example multi-GPU launch for two-stage T5 bidirectional sequence infilling.
# Adjust DATA_FILES to point to your locally downloaded NCBI chaperone FASTA/TXT files.
DATA_FILES=${DATA_FILES:-"data/molecular_chaperone_all.fasta data/molecular_chaperone_archaea.fasta"}
OUTPUT_DIR=${OUTPUT_DIR:-"outputs/t5_solubility"}

python3 -m src.train_t5_infilling \
  --model-name google/flan-t5-base \
  --data-files $DATA_FILES \
  --output-dir "$OUTPUT_DIR" \
  --stage both \
  --mask-mode random \
  --mask-ratio 0.15 \
  --max-seq-length 1024 \
  --max-length 1024 \
  --pretrain-epochs 15 \
  --infill-epochs 15 \
  --pretrain-lr 3e-4 \
  --infill-lr 1e-4 \
  --batch-size 16 \
  --seed 42
