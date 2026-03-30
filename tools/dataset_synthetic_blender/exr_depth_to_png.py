#!/usr/bin/env python3
"""Convert Blender OpenEXR depth output to 16-bit PNG + sidecar JSON (+ caption).

Blender's Z pass is distance along view ray in Blender units (meters if scale applied).

Usage:
  python exr_depth_to_png.py synthetic_blender_out/frame_0000
Expects frame_0000####.exr from CompositorNodeOutputFile (adjust glob below).
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import cv2
import numpy as np

try:
    import OpenEXR
    import Imath
except ImportError:
    print("pip install OpenEXR", file=sys.stderr)
    raise

TRIGGER = "PC-SCAN-DATA"


def _pick_depth_channel_name(header: dict) -> str:
    channels = header.get("channels") or {}
    names = list(channels.keys())
    if not names:
        raise ValueError("EXR has no channels")
    for prefer in ("V", "Y", "R", "G", "B", "A", "Z", "depth", "Depth"):
        if prefer in channels:
            return prefer
    return names[0]


def read_exr_depth(path: Path) -> np.ndarray:
    exr = OpenEXR.InputFile(str(path))
    try:
        header = exr.header()
        dw = header["dataWindow"]
        w = dw.max.x - dw.min.x + 1
        h = dw.max.y - dw.min.y + 1
        ch_name = _pick_depth_channel_name(header)
        last_err: Exception | None = None
        for pt_id in (Imath.PixelType.FLOAT, Imath.PixelType.HALF):
            pt = Imath.PixelType(pt_id)
            try:
                raw = exr.channel(ch_name, pt)
            except Exception as e:  # noqa: BLE001
                last_err = e
                continue
            if pt_id == Imath.PixelType.FLOAT:
                arr = np.frombuffer(raw, dtype=np.float32).reshape(h, w)
            else:
                arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(h, w)
            return arr
        raise OSError(f"Could not read EXR channel {ch_name!r}: {last_err}") from last_err
    finally:
        exr.close()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("prefix", type=str, help="Path prefix e.g. synthetic_blender_out/frame_0000")
    p.add_argument("--rgb", type=Path, default=None, help="RGB PNG path if not default")
    args = p.parse_args()
    base = Path(args.prefix)
    parent = base.parent
    stem = base.name

    exr_candidates = sorted(glob.glob(str(parent / f"{stem}*.exr")))
    if not exr_candidates:
        print("No EXR found for prefix", base, file=sys.stderr)
        sys.exit(1)
    exr_path = Path(exr_candidates[0])
    depth = read_exr_depth(exr_path)
    h, w = depth.shape

    rgb_path = args.rgb or (parent / f"{stem}.png")
    if not rgb_path.is_file():
        rgb_path = parent / f"{stem}_rgb.png"
    if not rgb_path.is_file():
        print("RGB not found; provide --rgb", file=sys.stderr)
        sys.exit(1)

    valid = np.isfinite(depth) & (depth > 0)
    if not np.any(valid):
        sys.exit("No valid depth")
    zs = depth[valid]
    zn = float(np.percentile(zs, 2))
    zf = float(np.percentile(zs, 98))

    norm = np.zeros_like(depth, dtype=np.float64)
    norm[valid] = (depth[valid] - zn) / (zf - zn)
    norm = np.clip(norm, 0.0, 1.0)
    depth_u16 = np.where(valid, (norm * 65535.0).astype(np.uint16), 0)

    # Intrinsics: approximate from default 35mm on 1024 square (Blender default sensor)
    sensor_w_mm = 36.0
    focal_px = (35.0 / sensor_w_mm) * w
    fx = fy = float(focal_px)
    cx = (w - 1) / 2.0
    cy = (h - 1) / 2.0

    out_img = parent / "10_pcscan"
    out_cond = parent / "conditioning"
    out_meta = parent / "meta"
    for d in (out_img, out_cond, out_meta):
        d.mkdir(exist_ok=True)

    stem_out = stem
    depth_png = out_img / f"{stem_out}_depth.png"
    meta_path = out_meta / f"{stem_out}_depth.json"
    cap_path = out_img / f"{stem_out}_depth.txt"
    cond_path = out_cond / f"{stem_out}_rgb.png"

    depth_bgr = cv2.cvtColor(depth_u16, cv2.COLOR_GRAY2BGR)
    cv2.imwrite(str(depth_png), depth_bgr)
    bgr = cv2.imread(str(rgb_path))
    if bgr.shape[0] != h or bgr.shape[1] != w:
        bgr = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(cond_path), bgr)

    cap = (
        f"{TRIGGER}, forward-facing pinhole view, depth-coded render from Blender (compositor EXR), "
        f"normalized depth {zn:.1f}m–{zf:.1f}m, photoreal synthetic, high point density."
    )
    cap_path.write_text(cap, encoding="utf-8")

    meta = {
        "encoding": "depth_png16u_linear",
        "z_near_m": zn,
        "z_far_m": zf,
        "width": w,
        "height": h,
        "fx": fx,
        "fy": fy,
        "cx": cx,
        "cy": cy,
        "trigger": TRIGGER,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("Wrote", depth_png, cond_path, meta_path)


if __name__ == "__main__":
    main()
