"""Command-line interface and sharded execution driver for ``plm-precompute``."""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
from typing import Sequence

import pyarrow as pa
import pyarrow.parquet as pq
import torch
from tqdm import tqdm

from plm_precompute.io import (
    make_schema,
    read_fasta,
    resolve_gencode_files,
    select_shard,
    to_table,
)
from plm_precompute.models import ESM2_MODELS, ESMC_MODELS, load_backend
from plm_precompute.scoring import ScoringConfig, score_sequences

logging.basicConfig(format="%(asctime)s %(levelname)s %(message)s", level=logging.INFO)
log = logging.getLogger(__name__)


def build_parser(
    *,
    description: str,
    model_choices: Sequence[str] | None = None,
    default_model: str = "esmc_600m",
    include_esmc_backend_flag: bool = True,
) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=description,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--out-dir",
        required=True,
        type=Path,
        help="Output directory for Parquet shards",
    )
    parser.add_argument(
        "--gencode-dir",
        type=Path,
        default=None,
        help="Directory containing GENCODE pc_translations.fa.gz and annotation.gtf.gz",
    )
    parser.add_argument(
        "--fasta",
        type=Path,
        default=None,
        help="Path to GENCODE pc_translations FASTA or any custom protein FASTA",
    )
    parser.add_argument(
        "--gtf",
        type=Path,
        default=None,
        help="Path to GENCODE annotation GTF (required for --scope canonical)",
    )
    parser.add_argument(
        "--scope",
        default="isoforms",
        choices=["canonical", "isoforms"],
        help="Score Ensembl_canonical proteins (~20k) or all protein isoforms (~94k / all FASTA entries)",
    )
    parser.add_argument(
        "--canonical-only",
        action="store_true",
        help="Alias for --scope canonical",
    )

    model_kwargs: dict = {"default": default_model}
    if model_choices is not None:
        model_kwargs["choices"] = list(model_choices)
        model_kwargs["help"] = f"Model checkpoint ({', '.join(model_choices)})"
    else:
        model_kwargs["help"] = (
            "Registered alias (esmc_300m/600m/6b, esm2_8m/35m/150m/650m/3b/15b) "
            "or any Hugging Face AutoModelForMaskedLM repo ID"
        )
    parser.add_argument("--model", **model_kwargs)

    if include_esmc_backend_flag:
        parser.add_argument(
            "--backend",
            default="auto",
            choices=["auto", "hf", "esm"],
            help="ESM-C loader backend (auto: native HF transformers>=5.x or 6b, else esm SDK)",
        )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Pass trust_remote_code=True when loading custom Hugging Face pLMs",
    )
    parser.add_argument(
        "--scoring",
        default="masked_marginal_multi",
        choices=[
            "masked_marginal_multi",
            "multiplex_masked",
            "masked_marginal",
            "exact_masked",
            "wt_marginal",
        ],
        help=(
            "Zero-shot scoring method: "
            "'masked_marginal_multi' (alias 'multiplex_masked', default: 15%% multiplex masking, O(1) passes), "
            "'masked_marginal' (alias 'exact_masked': exact single-position masking, O(L) passes), "
            "or 'wt_marginal' (single unmasked pass)"
        ),
    )
    parser.add_argument(
        "--mask-prob",
        type=float,
        default=0.15,
        help="Mask fraction per forward pass for masked_marginal_multi",
    )
    parser.add_argument(
        "--n-repeats",
        type=int,
        default=10,
        help="Number of independent random partition repeats for masked_marginal_multi",
    )
    parser.add_argument(
        "--mask-seed",
        type=int,
        default=42,
        help="Base deterministic seed for masked_marginal_multi partitions",
    )
    parser.add_argument(
        "--mask-strategy",
        default="random",
        choices=["random", "spaced", "strided"],
        help="Mask partitioning strategy for masked_marginal_multi",
    )
    parser.add_argument(
        "--min-mask-distance",
        type=int,
        default=None,
        help="Minimum 1D spacing for --mask-strategy spaced (default: ceil(K/2))",
    )
    parser.add_argument(
        "--window",
        type=int,
        default=None,
        help="Max tokens per window incl. BOS/EOS (default: 2048 for ESM-C, 1024 for ESM-2)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=16384,
        help="Padded token budget per GPU forward batch",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=None,
        help="Optionally skip proteins longer than this many amino acids",
    )
    parser.add_argument("--n-shards", type=int, default=1, help="Total number of parallel shards")
    parser.add_argument(
        "--shard-index",
        type=int,
        default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)),
        help="0-based shard index (defaults to SLURM_ARRAY_TASK_ID or 0)",
    )
    parser.add_argument(
        "--proteins-per-step",
        type=int,
        default=256,
        help="Unique sequences scored per Parquet row group",
    )
    parser.add_argument(
        "--score-col",
        type=str,
        default=None,
        help="Output LLR column name (default: esmc_llr, esm2_llr, or llr)",
    )
    parser.add_argument("--limit", type=int, default=None, help="Limit unique sequences (for testing)")
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="PyTorch device (cuda, cuda:0, cpu)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Recompute shard even if output Parquet already exists",
    )
    return parser


def run_cli(
    argv: Sequence[str] | None = None,
    *,
    description: str = "Precompute proteome-wide missense variant effect scores with masked pLMs.",
    model_choices: Sequence[str] | None = None,
    default_model: str = "esmc_600m",
    include_esmc_backend_flag: bool = True,
) -> None:
    parser = build_parser(
        description=description,
        model_choices=model_choices,
        default_model=default_model,
        include_esmc_backend_flag=include_esmc_backend_flag,
    )
    args = parser.parse_args(argv)

    scope = "canonical" if args.canonical_only else args.scope
    fasta_path, gtf_path = resolve_gencode_files(args.gencode_dir, args.fasta, args.gtf)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / f"shard_{args.shard_index:04d}_of_{args.n_shards:04d}.parquet"
    if out_path.exists() and not args.overwrite:
        log.info(f"{out_path} already exists; skipping (pass --overwrite to recompute).")
        return

    records = read_fasta(fasta_path)
    log.info(f"Read {len(records):,} protein translations from {fasta_path}")
    work = select_shard(
        records,
        scope=scope,
        gtf_path=gtf_path,
        max_length=args.max_length,
        n_shards=args.n_shards,
        shard_index=args.shard_index,
        limit=args.limit,
    )
    n_res = sum(len(seq) for seq, _ in work)
    log.info(
        f"Shard {args.shard_index}/{args.n_shards} (scope={scope}): "
        f"{len(work):,} unique sequences, {sum(len(rs) for _, rs in work):,} proteins, {n_res:,} residues"
    )

    backend = load_backend(
        args.model,
        device=args.device,
        backend=getattr(args, "backend", "auto"),
        trust_remote_code=args.trust_remote_code,
    )
    window = args.window if args.window is not None else backend.default_window
    score_col = args.score_col if args.score_col is not None else backend.default_score_col
    schema = make_schema(score_col)

    cfg = ScoringConfig(
        scoring=args.scoring,
        mask_prob=args.mask_prob,
        n_repeats=args.n_repeats,
        mask_seed=args.mask_seed,
        mask_strategy=args.mask_strategy,
        min_mask_distance=args.min_mask_distance,
        window=window,
        max_tokens=args.max_tokens,
    )
    log.info(
        f"Loaded {args.model} on {args.device} | scoring={cfg.scoring} "
        f"(mask_prob={cfg.mask_prob}, R={cfg.n_repeats}, window={cfg.window}, col={score_col})"
    )

    # Atomic write: write to .parquet.tmp and rename on completion.
    tmp_path = out_path.with_suffix(".parquet.tmp")
    n_rows = 0
    with pq.ParquetWriter(tmp_path, schema, compression="zstd") as writer:
        steps = range(0, len(work), args.proteins_per_step)
        with tqdm(total=n_res, unit="aa", mininterval=30) as progress:
            for start in steps:
                chunk = work[start : start + args.proteins_per_step]
                log_probs = score_sequences([seq for seq, _ in chunk], backend, cfg)
                tables = [
                    to_table(rec, lp, score_col=score_col, schema=schema)
                    for (_, recs), lp in zip(chunk, log_probs)
                    for rec in recs
                ]
                table = pa.concat_tables(tables).unify_dictionaries()
                writer.write_table(table)
                n_rows += table.num_rows
                progress.update(sum(len(seq) for seq, _ in chunk))
    tmp_path.rename(out_path)
    log.info(f"Wrote {n_rows:,} substitutions to {out_path}")


def main() -> None:
    run_cli()


def main_esmc() -> None:
    run_cli(
        description="Precompute ESM-C (300M / 600M / 6B) missense LLR scores.",
        model_choices=list(ESMC_MODELS),
        default_model="esmc_600m",
        include_esmc_backend_flag=True,
    )


def main_esm2() -> None:
    run_cli(
        description="Precompute ESM-2 (8M–15B) missense LLR scores.",
        model_choices=list(ESM2_MODELS),
        default_model="esm2_650m",
        include_esmc_backend_flag=False,
    )
