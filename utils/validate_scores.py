#!/usr/bin/env python3
"""Validate precomputed missense score Parquet tables (and optionally check parity).

Checks:
  1. Required columns present and non-empty
  2. Zero nulls / NaNs / infs in the score column
  3. Unique protein count, total substitution count, and score summary statistics
  4. Optional ``--reference`` check: joins on (ensp_id, enst_id, protein_position, ref_aa, alt_aa)
     and reports max|diff|, MAE, and Pearson r.

Example:
  python utils/validate_scores.py --scores results/esmc_6b_canonical/shard_0000_of_0001.parquet
  python utils/validate_scores.py --scores new_shard.parquet --reference old_shard.parquet
"""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

KEY_COLS = ["ensp_id", "enst_id", "protein_position", "ref_aa", "alt_aa"]


def _detect_score_col(schema: pl.Schema, explicit: str | None) -> str:
    if explicit is not None:
        return explicit
    for cand in ("esmc_llr", "esm2_llr", "llr"):
        if cand in schema:
            return cand
    raise ValueError(f"Could not detect score column in {list(schema.keys())}; pass --score-col.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--scores",
        type=Path,
        required=True,
        help="Path to a Parquet file or directory of shard_*.parquet files",
    )
    parser.add_argument("--score-col", type=str, default=None)
    parser.add_argument(
        "--reference",
        type=Path,
        default=None,
        help="Optional reference Parquet file/dir to verify exact score parity",
    )
    parser.add_argument("--ref-col", type=str, default=None)
    parser.add_argument("--atol", type=float, default=1e-4, help="Max allowed |diff| for parity check")
    args = parser.parse_args()

    src = sorted(args.scores.glob("shard_*.parquet")) if args.scores.is_dir() else args.scores
    lf = pl.scan_parquet(src)
    schema = lf.collect_schema()
    scol = _detect_score_col(schema, args.score_col)

    for col in KEY_COLS:
        if col not in schema:
            raise ValueError(f"Missing required column {col!r} in {args.scores}")

    stats = lf.select(
        n_rows=pl.len(),
        n_proteins=pl.col("ensp_id").n_unique(),
        n_transcripts=pl.col("enst_id").n_unique(),
        n_null=pl.col(scol).is_null().sum(),
        n_nan=pl.col(scol).is_nan().sum(),
        n_inf=pl.col(scol).is_infinite().sum(),
        mean=pl.col(scol).mean(),
        std=pl.col(scol).std(),
        min=pl.col(scol).min(),
        max=pl.col(scol).max(),
    ).collect()
    row = stats.to_dicts()[0]
    print(f"Validated {args.scores} (score_col={scol}):")
    print(f"  rows={row['n_rows']:,} | proteins={row['n_proteins']:,} | transcripts={row['n_transcripts']:,}")
    print(f"  null={row['n_null']} | nan={row['n_nan']} | inf={row['n_inf']}")
    print(f"  mean={row['mean']:.4f} | std={row['std']:.4f} | range=[{row['min']:.4f}, {row['max']:.4f}]")

    assert row["n_rows"] > 0, "Empty score table!"
    assert row["n_null"] == 0 and row["n_nan"] == 0 and row["n_inf"] == 0, "Invalid score values found!"

    if args.reference is not None:
        ref_src = (
            sorted(args.reference.glob("shard_*.parquet"))
            if args.reference.is_dir()
            else args.reference
        )
        lf_ref = pl.scan_parquet(ref_src)
        rcol = _detect_score_col(lf_ref.collect_schema(), args.ref_col)
        joined = (
            lf.select([*KEY_COLS, pl.col(scol).cast(pl.Float64).alias("new")])
            .join(
                lf_ref.select([*KEY_COLS, pl.col(rcol).cast(pl.Float64).alias("ref")]),
                on=KEY_COLS,
                how="inner",
            )
            .select(
                n_matched=pl.len(),
                max_abs_diff=(pl.col("new") - pl.col("ref")).abs().max(),
                mae=(pl.col("new") - pl.col("ref")).abs().mean(),
                pearson_r=pl.corr("new", "ref"),
            )
            .collect()
            .to_dicts()[0]
        )
        print(
            f"Parity vs {args.reference}: matched={joined['n_matched']:,} | "
            f"max|diff|={joined['max_abs_diff']:.2e} | MAE={joined['mae']:.2e} | "
            f"r={joined['pearson_r']:.8f}"
        )
        assert joined["n_matched"] > 0, "No overlapping variants found with reference!"
        assert joined["max_abs_diff"] <= args.atol, (
            f"max|diff|={joined['max_abs_diff']:.2e} exceeds tolerance {args.atol:.2e}"
        )
    print("ALL CHECKS PASSED.")


if __name__ == "__main__":
    main()
