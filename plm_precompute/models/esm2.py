"""ESM-2 backend (8M–15B) matching our precomputed GENCODE v47 scores."""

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

ESM2_MODELS: dict[str, str] = {
    "esm2_8m": "facebook/esm2_t6_8M_UR50D",
    "esm2_35m": "facebook/esm2_t12_35M_UR50D",
    "esm2_150m": "facebook/esm2_t30_150M_UR50D",
    "esm2_650m": "facebook/esm2_t33_650M_UR50D",
    "esm2_3b": "facebook/esm2_t36_3B_UR50D",
    "esm2_15b": "facebook/esm2_t48_15B_UR50D",
}


class ESM2Backend(MaskedPLMBackend):
    """ESM-2 backend via Hugging Face ``AutoModelForMaskedLM`` with weight-safe ``Float32Head``."""

    default_window = 1024
    default_score_col = "esm2_llr"
    bos_offset = 1

    def __init__(self, model_name: str, device: str = "cuda"):
        if model_name not in ESM2_MODELS:
            raise ValueError(
                f"Unknown ESM-2 model {model_name!r}; expected one of {list(ESM2_MODELS)}"
            )
        self.model_name = model_name
        self.device = device
        os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
        from transformers import AutoModelForMaskedLM, AutoTokenizer

        repo_id = ESM2_MODELS[model_name]
        dtype = torch.bfloat16 if str(device).startswith("cuda") else torch.float32
        snap_dir = stage_hf_snapshot(repo_id, required_files=("config.json", "vocab.txt"))

        tmp_base = os.environ.get("SLURM_TMPDIR") or None
        with tempfile.TemporaryDirectory(prefix="esm2_ckpt_", dir=tmp_base) as tmp_dir:
            tmp_path = Path(tmp_dir)
            log.info(f"Staging {repo_id} from {snap_dir} -> {tmp_path}")
            for item in snap_dir.iterdir():
                if item.is_file():
                    shutil.copy2(item.resolve(), tmp_path / item.name)
            try:
                model = AutoModelForMaskedLM.from_pretrained(
                    tmp_path, dtype=dtype, device_map={"": device}, local_files_only=True
                )
            except TypeError:
                model = AutoModelForMaskedLM.from_pretrained(
                    tmp_path, torch_dtype=dtype, device_map={"": device}, local_files_only=True
                )
            tokenizer = AutoTokenizer.from_pretrained(tmp_path, local_files_only=True)

        model = model.eval()
        if hasattr(model, "lm_head"):
            # Deep-copy so weight-tied word_embeddings.weight remains in bf16
            model.lm_head = Float32Head(model.lm_head, deepcopy=True)

        self.model = model
        self.tokenizer = tokenizer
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
        attention_mask = (tokens != self.pad_token_id).long()
        out = self.model(input_ids=tokens, attention_mask=attention_mask)
        logits = out.logits.float()
        return torch.log_softmax(logits, dim=-1)[..., self.aa_token_ids]
