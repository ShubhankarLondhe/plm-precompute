"""FASTA/GENCODE I/O, isoform deduplication, sharding, and Parquet output."""

from __future__ import annotations

import gzip
import logging
import re
from pathlib import Path

import numpy as np
import pyarrow as pa

log = logging.getLogger(__name__)

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
_AA_INDEX = {a: i for i, a in enumerate(AMINO_ACIDS)}


def strip_version(ensembl_id: str) -> str:
    """Strip Ensembl version suffix while preserving `_PAR_Y` on chrY copies.

    Example: ``ENSP00000381192.4_PAR_Y`` -> ``ENSP00000381192_PAR_Y``.
    """
    return re.sub(r"\.\d+", "", ensembl_id)


def make_schema(score_col: str = "llr") -> pa.Schema:
    """Long-format Parquet schema matching our published GENCODE v47 tables."""
    return pa.schema(
        [
            ("ensp_id", pa.dictionary(pa.int32(), pa.string())),
            ("enst_id", pa.dictionary(pa.int32(), pa.string())),
            ("ensg_id", pa.dictionary(pa.int32(), pa.string())),
            ("gene_name", pa.dictionary(pa.int32(), pa.string())),
            ("protein_position", pa.int32()),
            ("ref_aa", pa.dictionary(pa.int8(), pa.string())),
            ("alt_aa", pa.dictionary(pa.int8(), pa.string())),
            (score_col, pa.float32()),
        ]
    )


def _open_text(path: str | Path):
    p = str(path)
    return gzip.open(p, "rt") if p.endswith(".gz") else open(p, "rt")


def read_gencode_translations(fasta_path: str | Path) -> list[dict]:
    """Parse a GENCODE ``pc_translations.fa[.gz]`` file into record dicts.

    Expected GENCODE header format:
        ``>ENSP|ENST|ENSG|OTTHUMG|OTTHUMT|transcript_name|gene_name|length``
    """
    records: list[dict] = []
    header: str | None = None
    seq_parts: list[str] = []

    def flush() -> None:
        if header is None:
            return
        fields = header.split("|")
        if len(fields) >= 7:
            # PAR_Y proteins reuse the chrX ENSP ID; only ENST/ENSG carry _PAR_Y.
            par_y = "_PAR_Y" if fields[1].endswith("_PAR_Y") else ""
            records.append(
                {
                    "ensp_id": strip_version(fields[0]) + par_y,
                    "enst_id": strip_version(fields[1]),
                    "ensg_id": strip_version(fields[2]),
                    "gene_name": fields[6],
                    "sequence": "".join(seq_parts).rstrip("*"),
                }
            )
        else:
            seq_id = header.split()[0]
            records.append(
                {
                    "ensp_id": seq_id,
                    "enst_id": seq_id,
                    "ensg_id": "",
                    "gene_name": seq_id,
                    "sequence": "".join(seq_parts).rstrip("*"),
                }
            )

    with _open_text(fasta_path) as fh:
        for line in fh:
            line = line.strip()
            if line.startswith(">"):
                flush()
                header, seq_parts = line[1:], []
            elif line:
                seq_parts.append(line)
    flush()
    return records


def read_fasta(fasta_path: str | Path) -> list[dict]:
    """Read either a GENCODE translations FASTA or any standard protein FASTA."""
    return read_gencode_translations(fasta_path)


def read_canonical_transcripts(gtf_path: str | Path) -> set[str]:
    """Return unversioned ENST IDs tagged ``Ensembl_canonical`` in a GENCODE GTF."""
    pattern = re.compile(r'transcript_id "([^"]+)"')
    canonical: set[str] = set()
    with _open_text(gtf_path) as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            fields = line.split("\t", 8)
            if fields[2] == "transcript" and 'tag "Ensembl_canonical"' in fields[8]:
                m = pattern.search(fields[8])
                if m:
                    canonical.add(strip_version(m.group(1)))
    return canonical


def resolve_gencode_files(
    gencode_dir: Path | None = None,
    fasta: Path | None = None,
    gtf: Path | None = None,
) -> tuple[Path, Path | None]:
    """Resolve FASTA and optional GTF paths from ``--gencode-dir`` or explicit flags."""
    if fasta is None and gencode_dir is not None:
        candidates = sorted(gencode_dir.glob("*pc_translations*.fa*"))
        if not candidates:
            raise FileNotFoundError(
                f"No *pc_translations*.fa* file found in {gencode_dir}. "
                "Run `python utils/download_gencode.py` first."
            )
        fasta = candidates[0]
    if gtf is None and gencode_dir is not None:
        candidates = sorted(gencode_dir.glob("*annotation*.gtf*"))
        if candidates:
            gtf = candidates[0]
    if fasta is None:
        raise ValueError("Provide either --fasta or --gencode-dir.")
    return Path(fasta), (Path(gtf) if gtf is not None else None)


def select_shard(
    records: list[dict],
    *,
    scope: str = "isoforms",
    gtf_path: str | Path | None = None,
    max_length: int | None = None,
    n_shards: int = 1,
    shard_index: int = 0,
    limit: int | None = None,
) -> list[tuple[str, list[dict]]]:
    """Filter records (canonical vs. isoforms), deduplicate sequences, and shard.

    Unique sequences are sorted by ``(len(seq), seq)`` and assigned round-robin
    across shards so every shard receives balanced compute work.
    """
    if scope == "canonical":
        if gtf_path is None:
            raise ValueError("--gtf (or --gencode-dir containing a GTF) is required for --scope canonical.")
        canonical = read_canonical_transcripts(gtf_path)
        records = [r for r in records if r["enst_id"] in canonical]
        log.info(f"{len(records)} proteins with an Ensembl_canonical transcript")
    elif scope != "isoforms":
        raise ValueError(f"Unknown scope: {scope!r} (expected 'canonical' or 'isoforms')")

    if max_length is not None:
        n_dropped = sum(len(r["sequence"]) > max_length for r in records)
        records = [r for r in records if len(r["sequence"]) <= max_length]
        log.info(f"Dropped {n_dropped} proteins longer than {max_length} aa")

    by_seq: dict[str, list[dict]] = {}
    for rec in records:
        by_seq.setdefault(rec["sequence"], []).append(rec)
    unique = sorted(by_seq, key=lambda s: (len(s), s))
    mine = unique[shard_index::n_shards]
    if limit is not None:
        mine = mine[:limit]
    return [(seq, by_seq[seq]) for seq in mine]


def to_table(
    record: dict,
    log_probs: np.ndarray,
    *,
    score_col: str = "llr",
    schema: pa.Schema | None = None,
) -> pa.Table:
    """Convert one protein's ``(L, 20)`` log-prob array to a long-format Arrow table."""
    if schema is None:
        schema = make_schema(score_col)

    seq = np.frombuffer(record["sequence"].encode(), dtype="S1").astype(str)
    ref_idx = np.array([_AA_INDEX.get(a, -1) for a in seq])
    # Non-canonical reference residues (X, U, B, Z, ...) have no ref log-prob.
    keep = ref_idx >= 0
    positions = np.flatnonzero(keep)
    ref_idx = ref_idx[keep]
    lp = log_probs[keep]

    llr = lp - lp[np.arange(len(positions)), ref_idx][:, None]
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
            score_col: pa.array(llr.reshape(-1)[is_sub], type=pa.float32()),
        },
        schema=schema,
    )
