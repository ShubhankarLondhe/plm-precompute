#!/usr/bin/env python3
"""Download GENCODE human protein-coding translations FASTA and annotation GTF.

Example:
  python utils/download_gencode.py --release 47 --out-dir data/gencode47
"""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

from tqdm import tqdm

BASE_URL = "https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human"


def download_file(url: str, dest: Path, overwrite: bool = False) -> None:
    if dest.exists() and not overwrite:
        print(f"Exists, skipping: {dest}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    print(f"Downloading {url} -> {dest}")
    with urllib.request.urlopen(url) as resp:
        total = int(resp.headers.get("Content-Length", 0)) or None
        with open(tmp, "wb") as out, tqdm(total=total, unit="B", unit_scale=True) as pbar:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
                pbar.update(len(chunk))
    tmp.rename(dest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--release", type=int, default=47, help="GENCODE human release (default: 47)")
    parser.add_argument("--out-dir", type=Path, required=True, help="Destination directory")
    parser.add_argument("--overwrite", action="store_true", help="Re-download existing files")
    args = parser.parse_args()

    rel = args.release
    files = [
        f"gencode.v{rel}.pc_translations.fa.gz",
        f"gencode.v{rel}.annotation.gtf.gz",
    ]
    for fname in files:
        url = f"{BASE_URL}/release_{rel}/{fname}"
        download_file(url, args.out_dir / fname, overwrite=args.overwrite)
    print(f"Done. GENCODE v{rel} files are ready in {args.out_dir}")


if __name__ == "__main__":
    main()
