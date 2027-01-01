#!/usr/bin/env python3
"""Enumerate all 19×L possible missense substitutions for human proteins.

Produces a Zstd-compressed Parquet table with columns:
  ensp_id, enst_id, ensg_id, gene_name, protein_position (1-based), ref_aa, alt_aa

Supports both:
  1. All human canonical proteins (--scope canonical)
  2. All human protein isoforms (--scope isoforms)
  3. Any custom protein FASTA (--fasta)

Examples:
  python utils/extract_missense.py --gencode-dir data/gencode47 \
      --scope canonical --out data/gencode47/canonical_missense.parquet

  python utils/extract_missense.py --gencode-dir data/gencode47 \
      --scope isoforms --out data/gencode47/all_isoforms_missense.parquet
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from plm_precompute.io import (
    AMINO_ACIDS,
    read_canonical_transcripts,
    read_fasta,
    resolve_gencode_files,
)

_AA_INDEX = {a: i for i, a in enumerate(AMINO_ACIDS)}

VARIANT_SCHEMA = pa.schema(
    [
        ("ensp_id", pa.dictionary(pa.int32(), pa.string())),
        ("enst_id", pa.dictionary(pa.int32(), pa.string())),
        ("ensg_id", pa.dictionary(pa.int32(), pa.string())),
        ("gene_name", pa.dictionary(pa.int32(), pa.string())),
        ("protein_position", pa.int32()),
        ("ref_aa", pa.dictionary(pa.int8(), pa.string())),
        ("alt_aa", pa.dictionary(pa.int8(), pa.string())),
    ]
)


def enumerate_protein_missense(record: dict) -> pa.Table:
    """Return an Arrow table of all 19×L canonical missense substitutions for one protein."""
    seq = np.frombuffer(record["sequence"].encode(), dtype="S1").astype(str)
    ref_idx = np.array([_AA_INDEX.get(a, -1) for a in seq])
    keep = ref_idx >= 0
    positions = np.flatnonzero(keep)
    ref_idx = ref_idx[keep]

    alt_idx = np.tile(np.arange(len(AMINO_ACIDS)), len(positions))
    pos_rep = np.repeat(positions, len(AMINO_ACIDS))
    ref_rep = np.repeat(ref_idx, len(AMINO_ACIDS))
    is_sub = alt_idx != ref_rep

    n = int(is_sub.sum())
    aa_dict = pa.array(list(AMINO_ACIDS))

    def _const(value: str) -> pa.DictionaryArray:
        return pa.DictionaryArray.from_arrays(
            pa.array(np.zeros(n, dtype=np.int32)), pa.array([value])
        )

    return pa.table(
        {
            "ensp_id": _const(record["ensp_id"]),
            "enst_id": _const(record["enst_id"]),
            "ensg_id": _const(record["ensg_id"]),
            "gene_name": _const(record["gene_name"]),
            "protein_position": pa.array(pos_rep[is_sub] + 1, type=pa.int32()),
            "ref_aa": pa.DictionaryArray.from_arrays(
                pa.array(ref_rep[is_sub].astype(np.int8)), aa_dict
            ),
            "alt_aa": pa.DictionaryArray.from_arrays(
                pa.array(alt_idx[is_sub].astype(np.int8)), aa_dict
            ),
        },
        schema=VARIANT_SCHEMA,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--gencode-dir", type=Path, default=None)
    parser.add_argument("--fasta", type=Path, default=None)
    parser.add_argument("--gtf", type=Path, default=None)
    parser.add_argument("--scope", default="canonical", choices=["canonical", "isoforms"])
    parser.add_argument("--out", type=Path, required=True, help="Output Parquet file")
    parser.add_argument("--chunk-size", type=int, default=512, help="Proteins per row group")
    args = parser.parse_args()

    fasta_path, gtf_path = resolve_gencode_files(args.gencode_dir, args.fasta, args.gtf)
    records = read_fasta(fasta_path)
    if args.scope == "canonical":
        if gtf_path is None:
            raise ValueError("--gtf or --gencode-dir with a GTF is required for --scope canonical")
        canonical = read_canonical_transcripts(gtf_path)
        records = [r for r in records if r["enst_id"] in canonical]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = args.out.with_suffix(".parquet.tmp")
    total_rows = 0
    with pq.ParquetWriter(tmp_path, VARIANT_SCHEMA, compression="zstd") as writer:
        for i in tqdm(range(0, len(records), args.chunk_size), desc="Enumerating missense"):
            batch = [enumerate_protein_missense(r) for r in records[i : i + args.chunk_size]]
            table = pa.concat_tables(batch).unify_dictionaries()
            writer.write_table(table)
            total_rows += table.num_rows
    tmp_path.rename(args.out)
    print(f"Wrote {total_rows:,} missense variants across {len(records):,} proteins -> {args.out}")


if __name__ == "__main__":
    main()
