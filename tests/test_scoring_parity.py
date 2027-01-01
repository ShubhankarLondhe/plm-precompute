"""Unit & parity tests verifying ``plm_precompute`` matches our precomputed scores."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
import torch

from plm_precompute.io import AMINO_ACIDS, make_schema, strip_version, to_table
from plm_precompute.models.base import MaskedPLMBackend
from plm_precompute.scoring import (
    ScoringConfig,
    best_window,
    build_mask_chunks,
    score_sequences,
    window_starts,
)


class _DummyBackend(MaskedPLMBackend):
    """Deterministic mock pLM backend for fast CPU tests."""

    default_window = 64
    default_score_col = "llr"
    bos_offset = 1

    @property
    def mask_token_id(self) -> int:
        return 32

    @property
    def pad_token_id(self) -> int:
        return 0

    def encode(self, sequence: str) -> torch.Tensor:
        aa_map = {a: i + 4 for i, a in enumerate(AMINO_ACIDS)}
        ids = [1] + [aa_map.get(a, 3) for a in sequence] + [2]
        return torch.tensor(ids, dtype=torch.long)

    def forward_log_probs(self, token_batch: list[torch.Tensor]) -> torch.Tensor:
        tokens = torch.nn.utils.rnn.pad_sequence(
            token_batch, batch_first=True, padding_value=self.pad_token_id
        )
        B, L = tokens.shape
        # Deterministic function of token positions + context sum
        ctx = tokens.float().sum(dim=1, keepdim=True).unsqueeze(-1) / 1000.0
        pos = torch.arange(L, dtype=torch.float32).view(1, L, 1)
        aa = torch.arange(len(AMINO_ACIDS), dtype=torch.float32).view(1, 1, -1)
        logits = torch.sin(pos * 0.13 + aa * 0.37 + ctx)
        return torch.log_softmax(logits, dim=-1)


def test_strip_version_preserves_par_y():
    assert strip_version("ENSP00000493376.2") == "ENSP00000493376"
    assert strip_version("ENSP00000381192.4_PAR_Y") == "ENSP00000381192_PAR_Y"


def test_deterministic_blake2b_partition_matches_legacy():
    seq = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQQIAAALEHHHHHH"
    k_base = max(1, math.ceil(1.0 / 0.15))
    digest = hashlib.blake2b(f"42:0:{seq}".encode("utf-8"), digest_size=8).digest()
    rng_a = np.random.default_rng(int.from_bytes(digest, "little"))
    rng_b = np.random.default_rng(int.from_bytes(digest, "little"))

    chunks = build_mask_chunks(len(seq), k_base, rng_a, mask_strategy="random")
    legacy_chunks = [c for c in np.array_split(rng_b.permutation(len(seq)), k_base) if len(c) > 0]

    assert len(chunks) == len(legacy_chunks) == 7
    for c1, c2 in zip(chunks, legacy_chunks):
        assert np.array_equal(c1, c2)
    covered = np.sort(np.concatenate(chunks))
    assert np.array_equal(covered, np.arange(len(seq)))


def test_window_stitching_covers_long_protein():
    L, win, stride = 3500, 2046, 1023
    starts = window_starts(L, win, stride)
    assert starts[0] == 0 and starts[-1] == L - win
    choice = best_window(L, starts, win)
    assert choice.shape == (L,)
    for i, w in enumerate(choice):
        assert starts[w] <= i < starts[w] + win


def test_scoring_batch_invariance_and_table_schema():
    backend = _DummyBackend()
    seqs = [
        "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY",
        "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQQIAAALE",
    ]
    cfg_small = ScoringConfig(
        scoring="masked_marginal_multi", mask_prob=0.15, n_repeats=3, window=64, max_tokens=128
    )
    cfg_large = ScoringConfig(
        scoring="masked_marginal_multi", mask_prob=0.15, n_repeats=3, window=64, max_tokens=4096
    )
    lp_small = score_sequences(seqs, backend, cfg_small)
    lp_large = score_sequences(seqs, backend, cfg_large)
    for a, b in zip(lp_small, lp_large):
        assert np.allclose(a, b, atol=1e-6)

    rec = {
        "ensp_id": "ENSP00000000001",
        "enst_id": "ENST00000000001",
        "ensg_id": "ENSG00000000001",
        "gene_name": "TEST1",
        "sequence": seqs[0],
    }
    schema = make_schema("esmc_llr")
    tbl = to_table(rec, lp_small[0], score_col="esmc_llr", schema=schema)
    assert tbl.num_rows == len(seqs[0]) * 19
    assert tbl.schema == schema
    assert tbl["esmc_llr"].null_count == 0


def test_all_three_scoring_modes_run_and_agree_on_shape():
    backend = _DummyBackend()
    seqs = ["ACDEFGHIKLMNPQRSTVWY", "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEV"]
    for mode in ("masked_marginal_multi", "multiplex_masked", "masked_marginal", "exact_masked", "wt_marginal"):
        cfg = ScoringConfig(scoring=mode, mask_prob=0.15, n_repeats=2, window=64, max_tokens=256)
        out = score_sequences(seqs, backend, cfg)
        assert len(out) == len(seqs)
        for seq, lp in zip(seqs, out):
            assert lp.shape == (len(seq), len(AMINO_ACIDS))
            assert np.all(np.isfinite(lp))


if __name__ == "__main__":
    test_strip_version_preserves_par_y()
    test_deterministic_blake2b_partition_matches_legacy()
    test_window_stitching_covers_long_protein()
    test_scoring_batch_invariance_and_table_schema()
    test_all_three_scoring_modes_run_and_agree_on_shape()
    print("All unit tests passed!")
