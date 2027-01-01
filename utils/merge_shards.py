#!/usr/bin/env python3
"""Merge sharded Parquet score files into a single sorted, deduplicated Parquet table.

Example:
  python utils/merge_shards.py \
      --in-dir results/esmc_6b_isoforms \
      --out results/esmc_6b_isoforms.parquet
"""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--in-dir", type=Path, required=True, help="Directory of shard_*.parquet files")
    parser.add_argument("--out", type=Path, required=True, help="Merged output Parquet path")
    parser.add_argument("--pattern", default="shard_*.parquet", help="Glob pattern for shards")
    parser.add_argument(
        "--sort",
        action="store_true",
        help="Sort by (ensp_id, protein_position, alt_aa) (uses more RAM on all-isoforms)",
    )
    args = parser.parse_args()

    shards = sorted(args.in_dir.glob(args.pattern))
    if not shards:
        raise FileNotFoundError(f"No files matching {args.pattern!r} in {args.in_dir}")

    print(f"Merging {len(shards)} shards from {args.in_dir} -> {args.out}")
    lf = pl.scan_parquet(shards)
    if args.sort:
        lf = lf.sort(["ensp_id", "protein_position", "alt_aa"])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = args.out.with_suffix(".parquet.tmp")
    lf.sink_parquet(tmp_path, compression="zstd")
    tmp_path.rename(args.out)

    n_rows = pl.scan_parquet(args.out).select(pl.len()).collect().item()
    print(f"Done. Wrote {n_rows:,} rows to {args.out}")


if __name__ == "__main__":
    main()
