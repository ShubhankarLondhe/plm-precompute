#!/usr/bin/env python3
"""Precompute ESM-2 (8M / 35M / 150M / 650M / 3B / 15B) missense variant effect scores.

Examples:
  # 1. All human canonical proteins (GENCODE v47, 15%-Mask R=10)
  python scripts/score_esm2.py --model esm2_15b --scope canonical \
      --gencode-dir data/gencode47 --out-dir results/esm2_15b_canonical

  # 2. All human protein isoforms (sharded)
  python scripts/score_esm2.py --model esm2_15b --scope isoforms \
      --gencode-dir data/gencode47 --out-dir results/esm2_15b_isoforms \
      --n-shards 32 --shard-index 0
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from plm_precompute.cli import main_esm2

if __name__ == "__main__":
    main_esm2()
