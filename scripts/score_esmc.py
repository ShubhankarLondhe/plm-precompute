#!/usr/bin/env python3
"""Precompute ESM-C (300M / 600M / 6B) missense variant effect scores.

Examples:
  # 1. All human canonical proteins (GENCODE v47, 15%-Mask R=10)
  python scripts/score_esmc.py --model esmc_6b --scope canonical \
      --gencode-dir data/gencode47 --out-dir results/esmc_6b_canonical

  # 2. All human protein isoforms (sharded)
  python scripts/score_esmc.py --model esmc_6b --scope isoforms \
      --gencode-dir data/gencode47 --out-dir results/esmc_6b_isoforms \
      --n-shards 16 --shard-index 0
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from plm_precompute.cli import main_esmc

if __name__ == "__main__":
    main_esmc()
