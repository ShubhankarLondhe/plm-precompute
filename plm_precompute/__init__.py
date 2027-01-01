"""plm-precompute: Fast, accurate proteome-wide missense VEP scoring with masked pLMs."""

from plm_precompute.io import (
    AMINO_ACIDS,
    make_schema,
    read_canonical_transcripts,
    read_fasta,
    read_gencode_translations,
    select_shard,
    to_table,
)
from plm_precompute.models import load_backend
from plm_precompute.scoring import (
    ScoringConfig,
    build_mask_chunks,
    score_sequences,
)

__version__ = "1.0.0"

__all__ = [
    "AMINO_ACIDS",
    "ScoringConfig",
    "build_mask_chunks",
    "load_backend",
    "make_schema",
    "read_canonical_transcripts",
    "read_fasta",
    "read_gencode_translations",
    "score_sequences",
    "select_shard",
    "to_table",
]
