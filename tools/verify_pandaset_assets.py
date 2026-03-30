#!/usr/bin/env python3
"""Verify that a PandaSet sequence folder contains camera JPEGs and LiDAR archives.

Metadata-only trees (JSON without .jpg / LiDAR pickles) fail validation until you download
full sensor payloads from https://pandaset.org/ and merge them into the sequence directory.

Usage:
  python tools/verify_pandaset_assets.py data/001
  python tools/verify_pandaset_assets.py data --all-sequences
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
from pathlib import Path


def _count_files(pattern: str) -> int:
    return len(glob.glob(pattern))


def verify_sequence(seq_dir: Path) -> tuple[bool, list[str]]:
    messages: list[str] = []
    ok = True
    if not seq_dir.is_dir():
        return False, [f"Not a directory: {seq_dir}"]

    lidar_gz = _count_files(str(seq_dir / "lidar" / "*.pkl.gz"))
    lidar_pk = _count_files(str(seq_dir / "lidar" / "*.pkl"))
    jpg_any = 0
    cam_root = seq_dir / "camera"
    if cam_root.is_dir():
        jpg_any = _count_files(str(cam_root / "*" / "*.jpg"))

    messages.append(
        f"{seq_dir.name}: lidar (*.pkl.gz)={lidar_gz}, lidar (*.pkl)={lidar_pk}, camera JPEGs={jpg_any}"
    )

    if lidar_gz == 0 and lidar_pk == 0:
        ok = False
        messages.append(
            "  Missing LiDAR payloads: expected lidar/*.pkl.gz or lidar/*.pkl (download full PandaSet sequence)."
        )
    if jpg_any == 0:
        ok = False
        messages.append(
            "  Missing camera images: expected camera/<name>/*.jpg (download full PandaSet sequence)."
        )

    lic = seq_dir / "LICENSE.txt"
    if lic.is_file():
        messages.append(f"  LICENSE.txt present: {lic}")
    else:
        messages.append("  Warning: LICENSE.txt not found next to sequence (keep PandaSet terms with data).")

    return ok, messages


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify PandaSet binary assets exist for training.")
    parser.add_argument(
        "path",
        type=str,
        help="Sequence directory (e.g. data/001) or parent data/ with --all-sequences",
    )
    parser.add_argument(
        "--all-sequences",
        action="store_true",
        help="Treat path as parent and verify every numeric subdirectory (001, 002, ...).",
    )
    args = parser.parse_args()
    root = Path(args.path).resolve()

    print("PandaSet attribution: see data/ATTRIBUTION.txt and per-sequence LICENSE.txt")
    print("Download: https://pandaset.org/\n")

    targets: list[Path]
    if args.all_sequences:
        targets = sorted(
            (p for p in root.iterdir() if p.is_dir() and p.name.isdigit()),
            key=lambda p: p.name,
        )
        if not targets:
            print(f"No numeric sequence folders under {root}")
            return 1
    else:
        targets = [root]

    all_ok = True
    for seq in targets:
        ok, msgs = verify_sequence(seq)
        all_ok = all_ok and ok
        for m in msgs:
            print(m)
        print()

    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
