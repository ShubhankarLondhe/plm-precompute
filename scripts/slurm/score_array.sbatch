#!/bin/bash
# Portable SLURM array template for sharded proteome-wide pLM missense scoring.
#
# Usage (example for 16 shards of ESM-C 6B across all human isoforms):
#   mkdir -p /path/to/output/logs
#   sbatch \
#     --array=0-15 \
#     -o /path/to/output/logs/esmc_6b_%A_%a.out \
#     -e /path/to/output/logs/esmc_6b_%A_%a.err \
#     --export=ALL,MODEL=esmc_6b,SCOPE=isoforms,GENCODE_DIR=/path/to/gencode47,OUT_DIR=/path/to/output/esmc_6b,N_SHARDS=16 \
#     scripts/slurm/score_array.sbatch

#SBATCH --job-name=plm-precompute
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00

set -euo pipefail

MODEL="${MODEL:?Set MODEL (e.g. esmc_6b, esm2_15b, or HF repo ID)}"
SCOPE="${SCOPE:-isoforms}"
GENCODE_DIR="${GENCODE_DIR:?Set GENCODE_DIR}"
OUT_DIR="${OUT_DIR:?Set OUT_DIR}"
N_SHARDS="${N_SHARDS:-16}"
SCORING="${SCORING:-masked_marginal_multi}"
N_REPEATS="${N_REPEATS:-10}"
MAX_TOKENS="${MAX_TOKENS:-16384}"
PYTHON_BIN="${PYTHON_BIN:-python}"

mkdir -p "${OUT_DIR}"

"${PYTHON_BIN}" scripts/score_proteome.py \
    --model "${MODEL}" \
    --scope "${SCOPE}" \
    --gencode-dir "${GENCODE_DIR}" \
    --out-dir "${OUT_DIR}" \
    --scoring "${SCORING}" \
    --n-repeats "${N_REPEATS}" \
    --max-tokens "${MAX_TOKENS}" \
    --n-shards "${N_SHARDS}" \
    --shard-index "${SLURM_ARRAY_TASK_ID:-0}"
