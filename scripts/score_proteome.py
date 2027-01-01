#!/usr/bin/env python3
"""Unified CLI for precomputing missense LLR scores with ANY masked pLM.

Supports:
  - ESM-C aliases: esmc_300m, esmc_600m, esmc_6b
  - ESM-2 aliases: esm2_8m, esm2_35m, esm2_150m, esm2_650m, esm2_3b, esm2_15b
  - Any Hugging Face AutoModelForMaskedLM checkpoint, e.g.:
      facebook/esm1b_t33_650M_UR50S
      facebook/esm1v_t33_650M_UR90S_1
      Rostlab/prot_bert

Example:
  python scripts/score_proteome.py --model facebook/esm1b_t33_650M_UR50S \
      --scope canonical --gencode-dir data/gencode47 --out-dir results/esm1b_canonical
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from plm_precompute.cli import main

if __name__ == "__main__":
    main()
