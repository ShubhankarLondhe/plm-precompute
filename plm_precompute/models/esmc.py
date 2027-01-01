"""ESM-C backend (300M / 600M / 6B) matching our precomputed GENCODE v47 scores."""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
from pathlib import Path

import torch

from plm_precompute.models.base import (
    Float32Head,
    MaskedPLMBackend,
    resolve_aa_token_ids,
    stage_hf_snapshot,
)

log = logging.getLogger(__name__)

ESMC_MODELS: dict[str, str] = {
    "esmc_300m": "biohub/ESMC-300M",
    "esmc_600m": "biohub/ESMC-600M",
    "esmc_6b": "biohub/ESMC-6B",
}


def _has_native_hf_esmc() -> bool:
    try:
        import transformers

        return hasattr(transformers, "EsmcForMaskedLM")
    except ImportError:
        return False


class ESMCBackend(MaskedPLMBackend):
    """ESM-C backend using native HF ``EsmcForMaskedLM`` (with ``esm`` SDK fallback)."""

    default_window = 2048
    default_score_col = "esmc_llr"
    bos_offset = 1

    def __init__(
        self,
        model_name: str,
        device: str = "cuda",
        backend: str = "auto",
    ):
        if model_name not in ESMC_MODELS:
            raise ValueError(
                f"Unknown ESM-C model {model_name!r}; expected one of {list(ESMC_MODELS)}"
            )
        self.model_name = model_name
        self.device = device
        use_hf = backend == "hf" or (
            backend == "auto" and (model_name == "esmc_6b" or _has_native_hf_esmc())
        )
        if use_hf:
            os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
            from transformers import AutoModelForMaskedLM, AutoTokenizer

            repo_id = ESMC_MODELS[model_name]
            dtype = torch.bfloat16 if str(device).startswith("cuda") else torch.float32
            snap_dir = stage_hf_snapshot(repo_id)

            tmp_base = os.environ.get("SLURM_TMPDIR") or None
            with tempfile.TemporaryDirectory(prefix="esmc_ckpt_", dir=tmp_base) as tmp_dir:
                tmp_path = Path(tmp_dir)
                log.info(f"Staging {repo_id} from {snap_dir} -> {tmp_path}")
                for item in snap_dir.iterdir():
                    if item.is_file():
                        shutil.copy2(item.resolve(), tmp_path / item.name)
                try:
                    model = AutoModelForMaskedLM.from_pretrained(
                        tmp_path, dtype=dtype, device_map={"": device}, local_files_only=True
                    )
                except (ValueError, KeyError, TypeError):
                    model = AutoModelForMaskedLM.from_pretrained(
                        tmp_path,
                        dtype=dtype,
                        trust_remote_code=True,
                        local_files_only=True,
                    ).to(device)
                tokenizer = AutoTokenizer.from_pretrained(tmp_path, local_files_only=True)

            model = model.eval()
            for head_attr in ("sequence_head", "lm_head"):
                if hasattr(model, head_attr):
                    setattr(model, head_attr, Float32Head(getattr(model, head_attr)))
                    break
            self._is_hf = True
            self.model = model
            self.tokenizer = tokenizer
        else:
            from esm.models.esmc import ESMC

            model = ESMC.from_pretrained(model_name, device=torch.device(device)).eval()
            model.sequence_head = Float32Head(model.sequence_head)
            self._is_hf = False
            self.model = model
            self.tokenizer = model.tokenizer

        self.aa_token_ids = resolve_aa_token_ids(self.tokenizer, device)

    @property
    def mask_token_id(self) -> int:
        return int(self.tokenizer.mask_token_id)

    @property
    def pad_token_id(self) -> int:
        return int(self.tokenizer.pad_token_id)

    def encode(self, sequence: str) -> torch.Tensor:
        ids = self.tokenizer(sequence, add_special_tokens=True)["input_ids"]
        return torch.tensor(ids, dtype=torch.long)

    @torch.no_grad()
    def forward_log_probs(self, token_batch: list[torch.Tensor]) -> torch.Tensor:
        device = getattr(self.model, "device", None) or next(self.model.parameters()).device
        tokens = torch.nn.utils.rnn.pad_sequence(
            token_batch, batch_first=True, padding_value=self.pad_token_id
        ).to(device)
        if self._is_hf:
            has_pad = bool((tokens == self.pad_token_id).any())
            kwargs = {"attention_mask": (tokens != self.pad_token_id).long()} if has_pad else {}
            out = self.model(input_ids=tokens, **kwargs)
            logits = (out.logits if hasattr(out, "logits") else out.sequence_logits).float()
        else:
            logits = self.model(sequence_tokens=tokens).sequence_logits.float()
        return torch.log_softmax(logits, dim=-1)[..., self.aa_token_ids]
