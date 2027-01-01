# plm-precompute

Fast, accurate, proteome-wide zero-shot missense variant effect scoring for masked protein language models (**ESM-C**, **ESM-2**, and any Hugging Face `AutoModelForMaskedLM` checkpoint).

## Overview

`plm-precompute` implements **15% multiplex masked-marginal scoring** ($K = 7$ disjoint 15%-masked forward passes per repeat, averaged over $R = 10$ independent repeats by default), reducing proteome-wide inference complexity from $O(L)$ to $O(1)$ forward passes per protein ($O(L)$ vs. $O(L^2)$ token evaluations) while matching or outperforming exact single-position masked-marginal scoring on large pLMs.

For each canonical residue position $i$ and each of the 19 canonical amino-acid substitutions, `plm-precompute` computes the log-likelihood ratio:

$$\mathrm{LLR}(i, \text{ref}_i \to \text{alt}) = \log p(x_i = \text{alt} \mid x_{\text{context}}) - \log p(x_i = \text{ref}_i \mid x_{\text{context}})$$

(more negative = more deleterious).

### Key Features

- **Human canonical & all-isoform support:** Out-of-the-box support for GENCODE human protein-coding translations (`--scope canonical` for ~20k Ensembl canonical proteins, `--scope isoforms` for all ~94k unique protein isoforms, preserving `_PAR_Y` IDs and deduplicating identical isoform sequences during GPU inference).
- **High-precision, deterministic scoring:** Uses `bfloat16` backbone + `Float32Head` (avoiding `bf16` logit quantization), 50%-overlapping window stitching for long proteins (`2048` tokens for ESM-C, `1024` tokens for ESM-2), and deterministic per-sequence BLAKE2b mask seeding.
- **Bring your own pLM:** Score with built-in **ESM-C** (`esmc_300m`, `esmc_600m`, `esmc_6b`), **ESM-2** (`esm2_8m`, `esm2_35m`, `esm2_150m`, `esm2_650m`, `esm2_3b`, `esm2_15b`), or pass **any Hugging Face `AutoModelForMaskedLM`** repo ID (e.g. `facebook/esm1b_t33_650M_UR50S`, `facebook/esm1v_t33_650M_UR90S_1`, `Rostlab/prot_bert`).
- **Cluster-ready:** Deterministic length-balanced sharding (`--n-shards`, `--shard-index`), automatic resume (skips finished shards), atomic Zstd-compressed Parquet writes, and a portable SLURM array template.

---

## Installation

Using [`uv`](https://docs.astral.sh/uv/) (recommended) or `pip`:

```bash
git clone https://github.com/ShubhankarLondhe/plm-precompute.git
cd plm-precompute
uv sync
# or: pip install -e .
```

Installing in editable mode also registers the `plm-precompute`, `plm-score-esmc`, and `plm-score-esm2` CLI commands.

---

## Quickstart

### 1. Download GENCODE Human Translations & GTF

```bash
python utils/download_gencode.py --release 47 --out-dir data/gencode47
```

### 2. Score Human Canonical Proteins or All Human Isoforms

**ESM-C (`esmc_300m`, `esmc_600m`, `esmc_6b`):**

```bash
# All human canonical proteins (15%-Mask, R=10)
python scripts/score_esmc.py \
    --model esmc_6b \
    --scope canonical \
    --gencode-dir data/gencode47 \
    --out-dir results/esmc_6b_canonical

# All human protein isoforms (sharded across 16 GPUs)
python scripts/score_esmc.py \
    --model esmc_6b \
    --scope isoforms \
    --gencode-dir data/gencode47 \
    --out-dir results/esmc_6b_isoforms \
    --n-shards 16 --shard-index 0
```

**ESM-2 (`esm2_8m`, `esm2_35m`, `esm2_150m`, `esm2_650m`, `esm2_3b`, `esm2_15b`):**

```bash
# All human canonical proteins (15%-Mask, R=10)
python scripts/score_esm2.py \
    --model esm2_15b \
    --scope canonical \
    --gencode-dir data/gencode47 \
    --out-dir results/esm2_15b_canonical

# All human protein isoforms (sharded across 32 GPUs)
python scripts/score_esm2.py \
    --model esm2_15b \
    --scope isoforms \
    --gencode-dir data/gencode47 \
    --out-dir results/esm2_15b_isoforms \
    --n-shards 32 --shard-index 0
```

**Your favourite Hugging Face masked pLM (or any custom FASTA):**

```bash
python scripts/score_proteome.py \
    --model facebook/esm1b_t33_650M_UR50S \
    --fasta my_proteins.fa \
    --out-dir results/esm1b_custom
```

### Scoring Modes (`--scoring`)

All scripts (`score_esmc.py`, `score_esm2.py`, `score_proteome.py`, and `score_array.sbatch`) support all three zero-shot scoring formulations via `--scoring`:

| `--scoring` value | Description | Forward passes / protein |
|---|---|---|
| `masked_marginal_multi` *(default; alias `multiplex_masked`)* | 15% multiplex masked-marginal (`--mask-prob 0.15`, `--n-repeats 10`, $K=7$ disjoint passes/repeat) | $7R = 70$ ($O(1)$) |
| `masked_marginal` *(alias `exact_masked`)* | Exact single-position masked-marginal (Meier et al., 2021) | $L$ ($O(L)$) |
| `wt_marginal` | Wild-type marginal (single unmasked forward pass) | $1$ ($O(1)$) |

```bash
# Wild-type marginal (fastest, 1 pass/protein)
python scripts/score_esmc.py --model esmc_6b --scope canonical \
    --scoring wt_marginal --gencode-dir data/gencode47 --out-dir results/esmc_6b_wt

# Exact single-position masked-marginal (L passes/protein)
python scripts/score_esmc.py --model esmc_6b --scope canonical \
    --scoring masked_marginal --gencode-dir data/gencode47 --out-dir results/esmc_6b_exact

# 15% multiplex masked-marginal (default, R=10)
python scripts/score_esmc.py --model esmc_6b --scope canonical \
    --scoring masked_marginal_multi --n-repeats 10 \
    --gencode-dir data/gencode47 --out-dir results/esmc_6b_m15_r10
```

### 3. Merge Shards & Validate Output

```bash
# Merge sharded Parquets into a single Zstd Parquet file
python utils/merge_shards.py \
    --in-dir results/esmc_6b_canonical \
    --out results/esmc_6b_canonical.parquet

# Run integrity checks (and optionally check parity vs. a reference shard)
python utils/validate_scores.py \
    --scores results/esmc_6b_canonical.parquet
```

### 4. Enumerate All Missense Variants (Without Running a Model)

```bash
python utils/extract_missense.py \
    --gencode-dir data/gencode47 \
    --scope canonical \
    --out data/gencode47/canonical_missense.parquet
```

### 5. Running on a SLURM Cluster

```bash
mkdir -p /path/to/output/logs
sbatch \
    --array=0-15 \
    -o /path/to/output/logs/esmc_6b_%A_%a.out \
    -e /path/to/output/logs/esmc_6b_%A_%a.err \
    --export=ALL,MODEL=esmc_6b,SCOPE=isoforms,GENCODE_DIR=/path/to/gencode47,OUT_DIR=/path/to/output/esmc_6b,N_SHARDS=16 \
    scripts/slurm/score_array.sbatch
```

---

## Output Parquet Schema

| Column | Type | Description |
|---|---|---|
| `ensp_id` | `dictionary<int32, string>` | Unversioned Ensembl protein ID (preserving `_PAR_Y`) |
| `enst_id` | `dictionary<int32, string>` | Unversioned Ensembl transcript ID |
| `ensg_id` | `dictionary<int32, string>` | Unversioned Ensembl gene ID |
| `gene_name` | `dictionary<int32, string>` | HGNC gene symbol |
| `protein_position` | `int32` | 1-based residue index |
| `ref_aa` | `dictionary<int8, string>` | Wild-type amino acid |
| `alt_aa` | `dictionary<int8, string>` | Mutant amino acid (`alt_aa != ref_aa`) |
| `esmc_llr` / `esm2_llr` / `llr` | `float32` | Log-likelihood ratio (more negative = more deleterious) |

---

## Repository Structure

```text
plm-precompute/
├── plm_precompute/              # Core Python library
│   ├── io.py                    # GENCODE & generic FASTA I/O, deduplication, sharding, Parquet
│   ├── scoring.py               # 15% multiplex, exact masked, & WT-marginal scoring engine
│   ├── cli.py                   # Shared CLI driver
│   └── models/
│       ├── base.py              # MaskedPLMBackend interface & Float32Head
│       ├── esmc.py              # ESM-C backend (300M / 600M / 6B)
│       ├── esm2.py              # ESM-2 backend (8M–15B)
│       └── hf_mlm.py            # Generic Hugging Face AutoModelForMaskedLM backend
├── scripts/
│   ├── score_esmc.py            # ESM-C entry point
│   ├── score_esm2.py            # ESM-2 entry point
│   ├── score_proteome.py        # Unified entry point for any supported/HF pLM
│   └── slurm/score_array.sbatch # Portable SLURM array template
├── utils/
│   ├── download_gencode.py      # Download GENCODE translations FASTA & GTF
│   ├── extract_missense.py      # Enumerate all 19×L canonical or all-isoform missense variants
│   ├── merge_shards.py          # Merge sharded Parquets into one file
│   └── validate_scores.py       # Integrity & reference parity validation
└── tests/
    └── test_scoring_parity.py   # Deterministic chunking, windowing, & schema tests
```

## Extending to a New pLM Family

If your model is a standard Hugging Face `AutoModelForMaskedLM`, pass its repo ID directly to `scripts/score_proteome.py --model <org/repo>`. For non-standard architectures, subclass `MaskedPLMBackend` in `plm_precompute/models/base.py` (4 small methods: `mask_token_id`, `pad_token_id`, `encode`, `forward_log_probs`) and register it in `plm_precompute/models/__init__.py`.

## License

MIT
