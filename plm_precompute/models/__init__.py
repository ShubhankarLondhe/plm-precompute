"""Model registry and factory for ESM-C, ESM-2, and custom Hugging Face masked pLMs."""

from __future__ import annotations

from plm_precompute.models.base import MaskedPLMBackend
from plm_precompute.models.esm2 import ESM2_MODELS, ESM2Backend
from plm_precompute.models.esmc import ESMC_MODELS, ESMCBackend
from plm_precompute.models.hf_mlm import HFMaskedLMBackend

KNOWN_MODELS: dict[str, str] = {**ESMC_MODELS, **ESM2_MODELS}


def load_backend(
    model_name_or_repo: str,
    device: str = "cuda",
    *,
    backend: str = "auto",
    trust_remote_code: bool = False,
) -> MaskedPLMBackend:
    """Instantiate the appropriate ``MaskedPLMBackend`` for a model alias or HF repo ID.

    Examples:
      - ``load_backend("esmc_6b")`` -> ``ESMCBackend``
      - ``load_backend("esm2_15b")`` -> ``ESM2Backend``
      - ``load_backend("facebook/esm1b_t33_650M_UR50S")`` -> ``HFMaskedLMBackend``
    """
    if model_name_or_repo in ESMC_MODELS:
        return ESMCBackend(model_name_or_repo, device=device, backend=backend)
    if model_name_or_repo in ESM2_MODELS:
        return ESM2Backend(model_name_or_repo, device=device)
    return HFMaskedLMBackend(
        model_name_or_repo, device=device, trust_remote_code=trust_remote_code
    )


__all__ = [
    "ESM2_MODELS",
    "ESMC_MODELS",
    "KNOWN_MODELS",
    "ESM2Backend",
    "ESMCBackend",
    "HFMaskedLMBackend",
    "MaskedPLMBackend",
    "load_backend",
]
