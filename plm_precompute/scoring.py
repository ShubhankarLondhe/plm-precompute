"""Core zero-shot missense scoring engine for masked protein language models.

Supports three scoring modes:
  - ``masked_marginal_multi`` (default): 15% multiplex masked-marginal scoring
    (K = ceil(1 / mask_prob) = 7 disjoint passes per repeat, averaged over R repeats).
    O(1) forward passes per protein; matches or outperforms exact masked-marginal
    on large ESM-2 and ESM-C checkpoints.
  - ``masked_marginal``: exact single-position masked-marginal scoring (L passes/protein).
  - ``wt_marginal``: single unmasked wild-type forward pass per protein (1 pass/protein).
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import numpy as np

from plm_precompute.io import AMINO_ACIDS
from plm_precompute.models.base import MaskedPLMBackend


@dataclass
class ScoringConfig:
    """Parameters governing zero-shot missense scoring."""

    scoring: str = "masked_marginal_multi"
    mask_prob: float = 0.15
    n_repeats: int = 10
    mask_seed: int = 42
    mask_strategy: str = "random"
    min_mask_distance: int | None = None
    window: int = 2048
    max_tokens: int = 16384


def window_starts(length: int, window: int, stride: int) -> list[int]:
    """Start offsets of windows covering ``[0, length)``; last window ends at ``length``."""
    if length <= window:
        return [0]
    starts = list(range(0, length - window, stride))
    return starts + [length - window]


def best_window(length: int, starts: list[int], window: int) -> np.ndarray:
    """For each residue, index of the window where it sits furthest from either edge."""
    pos = np.arange(length)[:, None]
    starts_arr = np.asarray(starts)[None, :]
    inside = (pos >= starts_arr) & (pos < starts_arr + window)
    margin = np.minimum(pos - starts_arr, starts_arr + window - 1 - pos)
    margin = np.where(inside, margin, -1)
    return margin.argmax(axis=1)


def build_mask_chunks(
    length: int,
    k_base: int,
    rng: np.random.Generator,
    mask_strategy: str = "random",
    min_mask_distance: int | None = None,
) -> list[np.ndarray]:
    """Partition ``[0, ..., length - 1]`` into ``<= k_base`` disjoint mask index arrays.

    Strategies:
      - ``random``: uniform random permutation split into ``k`` chunks.
      - ``strided``: deterministic strided groups ``{g, g+k, g+2k, ...}``.
      - ``spaced``: shift-invariant block-stratified random partition guaranteeing
        minimum 1D spacing ``>= min_mask_distance`` (default ``ceil(k / 2)``).
    """
    if length <= 0:
        return []
    k = min(length, k_base)

    if mask_strategy == "random":
        perm = rng.permutation(length)
        return [chunk for chunk in np.array_split(perm, k) if len(chunk) > 0]

    if mask_strategy == "strided":
        return [np.arange(g, length, k, dtype=np.int64) for g in range(k)]

    if mask_strategy == "spaced":
        d_min = (
            max(1, (k + 1) // 2)
            if min_mask_distance is None
            else max(1, min(int(min_mask_distance), k))
        )
        max_shift = k - d_min
        offset = int(rng.integers(k))
        n_blocks = (length + offset + k - 1) // k

        group_lists: list[list[int]] = [[] for _ in range(k)]
        prev_pos = rng.permutation(k)
        for g in range(k):
            p = int(prev_pos[g]) - offset
            if 0 <= p < length:
                group_lists[g].append(p)

        for b in range(1, n_blocks):
            base = b * k - offset
            order = np.argsort(-prev_pos)
            used = [False] * k
            curr_pos = np.empty(k, dtype=np.int64)
            for g in order:
                g_int = int(g)
                lo = max(0, int(prev_pos[g_int]) - max_shift)
                candidates = [s for s in range(lo, k) if not used[s]]
                slot = candidates[int(rng.integers(len(candidates)))]
                used[slot] = True
                curr_pos[g_int] = slot
                p = base + slot
                if 0 <= p < length:
                    group_lists[g_int].append(p)
            prev_pos = curr_pos

        return [np.asarray(gl, dtype=np.int64) for gl in group_lists if gl]

    raise ValueError(f"Unknown mask_strategy: {mask_strategy!r}")


def score_wt_marginal(
    windows: list[str],
    backend: MaskedPLMBackend,
    max_tokens: int,
) -> list[np.ndarray]:
    """Per window, ``(window_len, 20)`` log-probs from a single unmasked forward pass."""
    order = sorted(range(len(windows)), key=lambda i: len(windows[i]))
    out: list[np.ndarray | None] = [None] * len(windows)
    batch: list[int] = []
    bos = backend.bos_offset

    def _run(idxs: list[int]) -> None:
        tokens = [backend.encode(windows[i]) for i in idxs]
        lp = backend.forward_log_probs(tokens)
        for j, i in enumerate(idxs):
            out[i] = lp[j, bos : bos + len(windows[i])].cpu().numpy()

    for i in order:
        padded = (len(windows[i]) + 2) * (len(batch) + 1)
        if batch and padded > max_tokens:
            _run(batch)
            batch = []
        batch.append(i)
    if batch:
        _run(batch)
    return out  # type: ignore[return-value]


def score_masked_marginal(
    windows: list[str],
    backend: MaskedPLMBackend,
    max_tokens: int,
) -> list[np.ndarray]:
    """Per window, ``(window_len, 20)`` log-probs with each position masked in turn."""
    out: list[np.ndarray] = []
    bos = backend.bos_offset
    mask_id = backend.mask_token_id

    for seq in windows:
        tokens = backend.encode(seq)
        n_per_batch = max(1, max_tokens // len(tokens))
        result = np.empty((len(seq), len(AMINO_ACIDS)), dtype=np.float32)
        for start in range(0, len(seq), n_per_batch):
            positions = range(start, min(start + n_per_batch, len(seq)))
            batch = []
            for p in positions:
                masked = tokens.clone()
                masked[p + bos] = mask_id
                batch.append(masked)
            lp = backend.forward_log_probs(batch)
            for j, p in enumerate(positions):
                result[p] = lp[j, p + bos].cpu().numpy()
        out.append(result)
    return out


def score_masked_marginal_single_repeat(
    windows: list[str],
    backend: MaskedPLMBackend,
    max_tokens: int,
    *,
    mask_prob: float = 0.15,
    seed: int = 42,
    repeat_idx: int = 0,
    mask_strategy: str = "random",
    min_mask_distance: int | None = None,
) -> list[np.ndarray]:
    """One partitioned masking pass covering 100% of positions in each window.

    Uses a deterministic per-sequence BLAKE2b seed keyed by ``(seed, repeat_idx, seq)``
    so scores are invariant to batching and sharding.
    """
    encoded = [backend.encode(seq) for seq in windows]
    out = [np.empty((len(seq), len(AMINO_ACIDS)), dtype=np.float32) for seq in windows]
    bos = backend.bos_offset
    mask_id = backend.mask_token_id

    tasks: list[tuple[int, int, np.ndarray]] = []
    k_base = max(1, math.ceil(1.0 / mask_prob))
    for w_idx, seq in enumerate(windows):
        L = len(seq)
        digest = hashlib.blake2b(
            f"{seed}:{repeat_idx}:{seq}".encode("utf-8"), digest_size=8
        ).digest()
        rng = np.random.default_rng(int.from_bytes(digest, "little"))
        for chunk in build_mask_chunks(
            L,
            k_base,
            rng,
            mask_strategy=mask_strategy,
            min_mask_distance=min_mask_distance,
        ):
            if len(chunk) > 0:
                tasks.append((w_idx, L, chunk))

    # Sort by length to minimize padding waste when packing across windows
    tasks.sort(key=lambda t: t[1])
    batch: list[tuple[int, int, np.ndarray]] = []

    def _run(batch_tasks: list[tuple[int, int, np.ndarray]]) -> None:
        token_batch = []
        for w_idx, _L, chunk in batch_tasks:
            masked = encoded[w_idx].clone()
            masked[chunk + bos] = mask_id
            token_batch.append(masked)
        lp = backend.forward_log_probs(token_batch)
        for j, (w_idx, _L, chunk) in enumerate(batch_tasks):
            out[w_idx][chunk] = lp[j, chunk + bos].cpu().numpy()

    for task in tasks:
        max_len = task[1] + 2
        if batch and max_len * (len(batch) + 1) > max_tokens:
            _run(batch)
            batch = []
        batch.append(task)
    if batch:
        _run(batch)
    return out


def score_masked_marginal_multi(
    windows: list[str],
    backend: MaskedPLMBackend,
    max_tokens: int,
    *,
    mask_prob: float = 0.15,
    n_repeats: int = 10,
    seed: int = 42,
    mask_strategy: str = "random",
    min_mask_distance: int | None = None,
) -> list[np.ndarray]:
    """Average log-probs across ``n_repeats`` independent partitioned masking repeats."""
    acc = [np.zeros((len(seq), len(AMINO_ACIDS)), dtype=np.float64) for seq in windows]
    for r in range(n_repeats):
        rep_lp = score_masked_marginal_single_repeat(
            windows,
            backend,
            max_tokens,
            mask_prob=mask_prob,
            seed=seed,
            repeat_idx=r,
            mask_strategy=mask_strategy,
            min_mask_distance=min_mask_distance,
        )
        for i, lp in enumerate(rep_lp):
            acc[i] += lp
    return [(a / float(n_repeats)).astype(np.float32) for a in acc]


def score_sequences(
    sequences: list[str],
    backend: MaskedPLMBackend,
    config: ScoringConfig,
) -> list[np.ndarray]:
    """Score protein sequences -> list of ``(L, 20)`` log-prob arrays stitched across windows."""
    window = config.window - 2  # reserve 2 positions for BOS/EOS
    stride = window // 2
    windows: list[str] = []
    owners: list[tuple[int, int]] = []
    for s, seq in enumerate(sequences):
        for start in window_starts(len(seq), window, stride):
            windows.append(seq[start : start + window])
            owners.append((s, start))

    mode = config.scoring
    if mode in ("masked_marginal", "exact_masked"):
        window_lp = score_masked_marginal(windows, backend, config.max_tokens)
    elif mode in ("masked_marginal_multi", "multiplex_masked"):
        window_lp = score_masked_marginal_multi(
            windows,
            backend,
            config.max_tokens,
            mask_prob=config.mask_prob,
            n_repeats=config.n_repeats,
            seed=config.mask_seed,
            mask_strategy=config.mask_strategy,
            min_mask_distance=config.min_mask_distance,
        )
    elif mode == "wt_marginal":
        window_lp = score_wt_marginal(windows, backend, config.max_tokens)
    else:
        raise ValueError(
            f"Unknown scoring mode: {mode!r} "
            "(expected 'masked_marginal_multi', 'masked_marginal', or 'wt_marginal')"
        )

    per_seq: dict[int, list[tuple[int, np.ndarray]]] = {}
    for (s, start), lp in zip(owners, window_lp):
        per_seq.setdefault(s, []).append((start, lp))

    results: list[np.ndarray] = []
    for s, seq in enumerate(sequences):
        parts = per_seq[s]
        if len(parts) == 1:
            results.append(parts[0][1])
            continue
        starts = [start for start, _ in parts]
        choice = best_window(len(seq), starts, window)
        lp = np.empty((len(seq), len(AMINO_ACIDS)), dtype=np.float32)
        for w, (start, part) in enumerate(parts):
            pos = np.flatnonzero(choice == w)
            lp[pos] = part[pos - start]
        results.append(lp)
    return results
