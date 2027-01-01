"""Generic Hugging Face ``AutoModelForMaskedLM`` backend for any masked pLM.

Works out of the box with ESM-1b (``facebook/esm1b_t33_650M_UR50S``),
ESM-1v (``facebook/esm1v_t33_650M_UR90S_1``), AMPLIFY (``chandar-lab/AMPLIFY_350M``),
ProtBERT (``Rostlab/prot_bert``), and other masked protein language models.
"""

from __future__ import annotations

import logging
import os

import torch

from plm_precompute.models.base import Float32Head, MaskedPLMBackend, resolve_aa_token_ids

log = logging.getLogger(__name__)


class HFMaskedLMBackend(MaskedPLMBackend):
    """Generic Hugging Face masked pLM backend with automatic ProtBERT-style spacing detection."""

    default_window = 1024
    default_score_col = "llr"
    bos_offset = 1

    def __init__(
        self,
        repo_id: str,
        device: str = "cuda",
        *,
        trust_remote_code: bool = False,
        space_separated: bool | None = None,
    ):
        os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
        from transformers import AutoModelForMaskedLM, AutoTokenizer

        self.repo_id = repo_id
        self.device = device
        dtype = torch.bfloat16 if str(device).startswith("cuda") else torch.float32

        tokenizer = AutoTokenizer.from_pretrained(
            repo_id, trust_remote_code=trust_remote_code
        )
        try:
            model = AutoModelForMaskedLM.from_pretrained(
                repo_id,
                dtype=dtype,
                trust_remote_code=trust_remote_code,
            ).to(device)
        except TypeError:
            model = AutoModelForMaskedLM.from_pretrained(
                repo_id,
                torch_dtype=dtype,
                trust_remote_code=trust_remote_code,
            ).to(device)

        model = model.eval()
        for head_attr in ("lm_head", "cls", "sequence_head"):
            if hasattr(model, head_attr):
                setattr(model, head_attr, Float32Head(getattr(model, head_attr), deepcopy=True))
                break

        self.model = model
        self.tokenizer = tokenizer
        self.aa_token_ids = resolve_aa_token_ids(self.tokenizer, device)

        # Auto-detect space-separated tokenizers (e.g. ProtBERT) vs char-level tokenizers (ESM)
        if space_separated is None:
            probe = tokenizer("ACDE", add_special_tokens=True)["input_ids"]
            self._space_separated = len(probe) < 6
        else:
            self._space_separated = space_separated

        # Infer reasonable default window from model config (capped at 2048)
        max_pos = getattr(model.config, "max_position_embeddings", None)
        if isinstance(max_pos, int) and 64 <= max_pos <= 4096:
            self.default_window = min(max_pos, 2048)

        log.info(
            f"Loaded generic HF MLM {repo_id} (window={self.default_window}, "
            f"space_separated={self._space_separated})"
        )

    @property
    def mask_token_id(self) -> int:
        return int(self.tokenizer.mask_token_id)

    @property
    def pad_token_id(self) -> int:
        return int(self.tokenizer.pad_token_id)

    def encode(self, sequence: str) -> torch.Tensor:
        text = " ".join(sequence) if self._space_separated else sequence
        ids = self.tokenizer(text, add_special_tokens=True)["input_ids"]
        return torch.tensor(ids, dtype=torch.long)

    @torch.no_grad()
    def forward_log_probs(self, token_batch: list[torch.Tensor]) -> torch.Tensor:
        device = getattr(self.model, "device", None) or next(self.model.parameters()).device
        tokens = torch.nn.utils.rnn.pad_sequence(
            token_batch, batch_first=True, padding_value=self.pad_token_id
        ).to(device)
        attention_mask = (tokens != self.pad_token_id).long()
        out = self.model(input_ids=tokens, attention_mask=attention_mask)
        logits = (out.logits if hasattr(out, "logits") else out.sequence_logits).float()
        return torch.log_softmax(logits, dim=-1)[..., self.aa_token_ids]
