"""Abstract interface and shared helpers for masked protein language model backends."""

from __future__ import annotations

import copy
import os
from abc import ABC, abstractmethod
from pathlib import Path

import torch

from plm_precompute.io import AMINO_ACIDS


class Float32Head(torch.nn.Module):
    """Run an LM output head in float32 on bf16 hidden states to avoid logit quantization.

    When ``deepcopy=True`` (required for weight-tied heads such as ESM-2), the head
    is deep-copied before casting so the input embedding table remains in bf16.
    """

    def __init__(self, head: torch.nn.Module, *, deepcopy: bool = False):
        super().__init__()
        self.head = copy.deepcopy(head).float() if deepcopy else head.float()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x.float())


def stage_hf_snapshot(repo_id: str, required_files: tuple[str, ...] = ()) -> Path:
    """Resolve a Hugging Face snapshot from local cache (avoiding NFS/CephFS filelocks),
    or download it via ``huggingface_hub.snapshot_download`` if not cached.
    """
    hf_home = Path(os.environ.get("HF_HOME") or (Path.home() / ".cache" / "huggingface"))
    repo_dir = hf_home / "hub" / f"models--{repo_id.replace('/', '--')}"
    ref_main = repo_dir / "refs" / "main"
    if ref_main.is_file():
        rev = ref_main.read_text().strip()
        snap = repo_dir / "snapshots" / rev
        if snap.is_dir() and all((snap / f).exists() for f in required_files):
            return snap

    from huggingface_hub import snapshot_download

    offline = os.environ.get("HF_HUB_OFFLINE", "").lower() in ("1", "true", "yes")
    return Path(snapshot_download(repo_id=repo_id, local_files_only=offline))


def resolve_aa_token_ids(tokenizer, device: str | torch.device) -> torch.Tensor:
    """Map the 20 canonical amino acids to token IDs and validate none map to UNK."""
    aa_ids = [tokenizer.convert_tokens_to_ids(a) for a in AMINO_ACIDS]
    unk_id = getattr(tokenizer, "unk_token_id", None)
    if not all(tid is not None and tid != unk_id for tid in aa_ids):
        raise ValueError(
            f"Tokenizer {type(tokenizer).__name__} failed to map all 20 canonical AAs: {aa_ids}"
        )
    return torch.tensor(aa_ids, device=device)


class MaskedPLMBackend(ABC):
    """Minimal interface any masked pLM must implement to work with ``plm-precompute``."""

    default_window: int = 1024
    default_score_col: str = "llr"
    bos_offset: int = 1

    @property
    @abstractmethod
    def mask_token_id(self) -> int:
        """Token ID for ``<mask>``."""

    @property
    @abstractmethod
    def pad_token_id(self) -> int:
        """Token ID for ``<pad>``."""

    @abstractmethod
    def encode(self, sequence: str) -> torch.Tensor:
        """Encode an amino-acid sequence into a 1D ``torch.long`` token tensor (with BOS/EOS)."""

    @abstractmethod
    def forward_log_probs(self, token_batch: list[torch.Tensor]) -> torch.Tensor:
        """Run a batch of 1D token tensors -> ``(B, L_max, 20)`` float32 log-probs over ``AMINO_ACIDS``."""
