#!/usr/bin/env python3
"""Generate synthetic RGB + depth-coded pairs (1024²) without Blender.

Uses pyrender + trimesh for a simple mesh scene. Output layout matches
tools/dataset_pandaset_pairs.py for Kohya and cpp/image_to_ply.

Install: pip install pyrender trimesh PyOpenGL PyOpenGL_accelerate

Example:
  python tools/dataset_synthetic_blender/pyrender_pairs.py --out dataset/synthetic_pairs --count 12
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

try:
    import pyrender
    import trimesh
except ImportError:
    print("pip install pyrender trimesh PyOpenGL PyOpenGL_accelerate", file=sys.stderr)
    raise

TRIGGER = "PC-SCAN-DATA"
SIZE = 1024
KOHYA_SUBSET_DIR = "10_pcscan"


def _caption(z_near: float, z_far: float, density: str) -> str:
    return (
        f"{TRIGGER}, forward-facing pinhole view, depth-coded synthetic range image, "
        f"normalized depth {z_near:.1f}m–{z_far:.1f}m, {density} point density, synthetic engine scene."
    )


def _scene_with_boxes(seed: int) -> tuple[pyrender.Scene, pyrender.PerspectiveCamera, float, float]:
    rng = np.random.default_rng(seed)
    scene = pyrender.Scene(ambient_light=[0.15, 0.15, 0.18], bg_color=[0.05, 0.06, 0.08, 1.0])

    floor = trimesh.creation.box(extents=(12.0, 12.0, 0.1))
    floor.apply_translation((0.0, 0.0, -0.05))
    scene.add(pyrender.Mesh.from_trimesh(floor, smooth=False))

    n_obj = int(rng.integers(4, 10))
    for _ in range(n_obj):
        kind = rng.choice(["box", "cylinder"])
        if kind == "box":
            ext = rng.uniform(0.4, 1.6, size=3)
            m = trimesh.creation.box(extents=ext)
        else:
            r, h = float(rng.uniform(0.2, 0.9)), float(rng.uniform(0.5, 2.0))
            m = trimesh.creation.cylinder(radius=r, height=h)
        pos = rng.uniform([-4, -4, 0.2], [4, 4, 2.0])
        m.apply_translation(pos)
        hue = rng.uniform(0.15, 0.85)
        color = np.array([hue, 0.55, 0.35, 1.0], dtype=np.float32)
        scene.add(pyrender.Mesh.from_trimesh(m, smooth=False))

    z_near, z_far = 0.5, 40.0
    cam = pyrender.PerspectiveCamera(yfov=np.pi / 3.0, aspectRatio=1.0, znear=z_near, zfar=z_far)
    cam_pose = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.8660254, -0.5, -6.0],
            [0.0, 0.5, 0.8660254, 2.8],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    scene.add(cam, pose=cam_pose)

    light = pyrender.DirectionalLight(color=np.ones(3), intensity=4.0)
    scene.add(light, pose=cam_pose)
    return scene, cam, z_near, z_far


def _intrinsics_from_camera(cam: pyrender.PerspectiveCamera, width: int, height: int) -> tuple[float, float, float, float]:
    yfov = cam.yfov
    fy = height / (2.0 * np.tan(yfov / 2.0))
    fx = fy / cam.aspectRatio
    cx = (width - 1) / 2.0
    cy = (height - 1) / 2.0
    return float(fx), float(fy), float(cx), float(cy)


def render_one(out_dir: Path, index: int, seed: int, sparse_factor: float) -> None:
    scene, cam, z_near, z_far = _scene_with_boxes(seed)
    r = pyrender.OffscreenRenderer(SIZE, SIZE)
    try:
        fx, fy, cx, cy = _intrinsics_from_camera(cam, SIZE, SIZE)
        color, depth = r.render(scene)
    finally:
        r.delete()

    if sparse_factor > 1.0:
        mask = np.random.default_rng(seed).random(depth.shape) > (1.0 / sparse_factor)
        depth = np.where(mask, np.nan, depth)

    valid = np.isfinite(depth) & (depth > 0)
    if not np.any(valid):
        return
    zs = depth[valid]
    zn = float(np.percentile(zs, 2))
    zf = float(np.percentile(zs, 98))
    if zf <= zn + 0.1:
        zn, zf = float(zs.min()), float(zs.max()) + 0.5

    norm = np.zeros_like(depth, dtype=np.float64)
    norm[valid] = (depth[valid] - zn) / (zf - zn)
    norm = np.clip(norm, 0.0, 1.0)
    depth_u16 = np.where(valid, (norm * 65535.0).astype(np.uint16), 0)

    bgr = cv2.cvtColor(color, cv2.COLOR_RGBA2BGR)
    depth_bgr = cv2.cvtColor(depth_u16, cv2.COLOR_GRAY2BGR)

    stem = f"synth_{index:04d}"
    img_dir = out_dir / KOHYA_SUBSET_DIR
    cond_dir = out_dir / "conditioning"
    meta_dir = out_dir / "meta"
    for d in (img_dir, cond_dir, meta_dir):
        d.mkdir(parents=True, exist_ok=True)

    depth_path = img_dir / f"{stem}_depth.png"
    rgb_path = cond_dir / f"{stem}_rgb.png"
    meta_path = meta_dir / f"{stem}_depth.json"
    cap_path = img_dir / f"{stem}_depth.txt"

    cv2.imwrite(str(depth_path), depth_bgr)
    cv2.imwrite(str(rgb_path), bgr)

    density = "sparse aerial-style" if sparse_factor >= 2.0 else "high terrestrial-style"
    cap = _caption(zn, zf, density)
    cap_path.write_text(cap, encoding="utf-8")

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
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("dataset/synthetic_pairs"))
    p.add_argument("--count", type=int, default=12)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    for i in range(args.count):
        sparse = 1.0 if i % 3 != 0 else 3.0
        render_one(out, i, args.seed + i * 17, sparse_factor=sparse)

    print(f"Wrote {args.count} synthetic pairs to {out}")


if __name__ == "__main__":
    main()
