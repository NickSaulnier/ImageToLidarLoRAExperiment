#!/usr/bin/env python3
"""Headless-safe synthetic RGB + depth pairs using only OpenCV and NumPy.

Output layout matches dataset_pandaset_pairs.py (10_pcscan/, conditioning/, meta/).

Example:
  python tools/dataset_synthetic_blender/cv_synthetic_pairs.py --out dataset/synthetic_pairs --count 16
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

TRIGGER = "PC-SCAN-DATA"
SIZE = 1024
# Kohya train_data_dir must be the parent of "{repeats}_name" folders (see dataset_pandaset_pairs.py).
KOHYA_SUBSET_DIR = "10_pcscan"


def _intrinsics(size: int, fov_deg: float) -> tuple[float, float, float, float]:
    f = (size / 2.0) / math.tan(math.radians(fov_deg) / 2.0)
    cx = cy = (size - 1) / 2.0
    return float(f), float(f), cx, cy


def _caption(zn: float, zf: float, density: str) -> str:
    return (
        f"{TRIGGER}, forward-facing pinhole view, depth-coded synthetic range image, "
        f"normalized depth {zn:.1f}m–{zf:.1f}m, {density}, procedural CV scene."
    )


def render_one(out_dir: Path, index: int, seed: int, sparse: bool) -> None:
    rng = np.random.default_rng(seed)
    rgb = np.zeros((SIZE, SIZE, 3), dtype=np.uint8)
    rgb[:] = (40, 44, 52)

    depth_m = np.full((SIZE, SIZE), np.nan, dtype=np.float32)
    fx, fy, cx, cy = _intrinsics(SIZE, 55.0)

    for _ in range(int(rng.integers(6, 14))):
        cx0 = float(rng.uniform(120, SIZE - 120))
        cy0 = float(rng.uniform(120, SIZE - 120))
        r = float(rng.uniform(40, 180))
        zc = float(rng.uniform(4.0, 22.0))
        color = tuple(int(c) for c in rng.integers(60, 255, size=3))
        cv2.circle(rgb, (int(cx0), int(cy0)), int(r), color, thickness=-1, lineType=cv2.LINE_AA)

        uu, vv = np.meshgrid(np.arange(SIZE, dtype=np.float32), np.arange(SIZE, dtype=np.float32))
        dist_px = np.sqrt((uu - cx0) ** 2 + (vv - cy0) ** 2)
        inside = dist_px <= r
        z = np.full_like(depth_m, np.nan)
        disc = np.sqrt(np.maximum(r**2 - (uu - cx0) ** 2 - (vv - cy0) ** 2, 0.0))
        z[inside] = zc - 0.35 * disc[inside] / r
        sel = inside & np.isfinite(z)
        cur = depth_m[sel]
        newz = z[sel]
        take = np.isnan(cur) | (newz < cur)
        depth_m[sel] = np.where(take, newz, cur)

    if sparse:
        drop = rng.random(depth_m.shape) < 0.65
        depth_m = np.where(drop, np.nan, depth_m)

    valid = np.isfinite(depth_m)
    if not np.any(valid):
        return
    zs = depth_m[valid]
    zn = float(np.percentile(zs, 2))
    zf = float(np.percentile(zs, 98))
    if zf <= zn + 0.05:
        zn, zf = float(zs.min()), float(zs.max()) + 0.5

    norm = np.zeros_like(depth_m, dtype=np.float64)
    norm[valid] = (depth_m[valid] - zn) / (zf - zn)
    norm = np.clip(norm, 0.0, 1.0)
    depth_u16 = np.where(valid, (norm * 65535.0).astype(np.uint16), 0)

    img_dir = out_dir / KOHYA_SUBSET_DIR
    cond_dir = out_dir / "conditioning"
    meta_dir = out_dir / "meta"
    for d in (img_dir, cond_dir, meta_dir):
        d.mkdir(parents=True, exist_ok=True)

    stem = f"synth_cv_{index:04d}"
    cv2.imwrite(str(img_dir / f"{stem}_depth.png"), cv2.cvtColor(depth_u16, cv2.COLOR_GRAY2BGR))
    cv2.imwrite(str(cond_dir / f"{stem}_rgb.png"), rgb)

    density = "sparse aerial-style subsampling" if sparse else "high terrestrial-style density"
    (img_dir / f"{stem}_depth.txt").write_text(_caption(zn, zf, density), encoding="utf-8")

    meta = {
        "encoding": "depth_png16u_linear",
        "z_near_m": zn,
        "z_far_m": zf,
        "width": SIZE,
        "height": SIZE,
        "fx": fx,
        "fy": fy,
        "cx": cx,
        "cy": cy,
        "trigger": TRIGGER,
    }
    (meta_dir / f"{stem}_depth.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("dataset/synthetic_pairs"))
    p.add_argument("--count", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    for i in range(args.count):
        render_one(out, i, args.seed + i * 31, sparse=(i % 4 == 0))
    print(f"Wrote {args.count} CV synthetic pairs to {out}")


if __name__ == "__main__":
    main()
