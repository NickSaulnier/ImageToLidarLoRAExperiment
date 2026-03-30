#!/usr/bin/env python3
"""Build 1024x1024 RGB + depth-coded LiDAR projection pairs for LoRA training.

Uses PandaSet's world-frame LiDAR points and geometry.projection() (camera extrinsics +
intrinsics). Depth is camera-frame Z; encoded to 16-bit PNG with z_near/z_far in a sidecar
JSON for the C++ image_to_ply tool.

Prerequisites: full sequence with lidar/*.pkl.gz or lidar/*.pkl and camera/*/*.jpg (see verify_pandaset_assets.py).
Training exports under out/10_pcscan/ for Kohya DreamBooth (train_data_dir = out).

Example:
  python tools/dataset_pandaset_pairs.py --sequence data/001 --camera front_camera --out dataset/lora_pairs \\
      --max-frames 60 --lidar-sensor 0
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

try:
    import pandaset.sensors as _pandaset_sensors
    from pandaset.geometry import projection as project_points
    from pandaset.sequence import Sequence
except ImportError as e:
    print(
        "Install Scale AI PandaSet devkit (not PyPI 'pandaset'): pip install "
        '"git+https://github.com/scaleapi/pandaset-devkit.git#subdirectory=python"',
        file=sys.stderr,
    )
    raise e

TRIGGER = "PC-SCAN-DATA"
OUT_SIZE = 1024
# Kohya sd-scripts DreamBooth layout: train_data_dir is the PARENT of folders named "{repeats}_{tokens}".
KOHYA_SUBSET_DIR = "10_pcscan"


def _apply_pandaset_lidar_file_extension(ext: str) -> None:
    """The devkit glob pattern is hardcoded to *.pkl.gz; some trees use uncompressed *.pkl."""

    def _fget(_self: object) -> str:
        return ext

    _pandaset_sensors.Lidar._data_file_extension = property(_fget)


def _resolve_lidar_extension(lidar_dir: Path, override: str) -> str:
    if override == "pkl.gz":
        return "pkl.gz"
    if override == "pkl":
        return "pkl"
    if any(lidar_dir.glob("*.pkl.gz")):
        return "pkl.gz"
    if any(lidar_dir.glob("*.pkl")):
        return "pkl"
    return "pkl.gz"


def _nearest_index(stamps: list[float], t: float) -> int:
    return min(range(len(stamps)), key=lambda i: abs(stamps[i] - t))


def _pil_to_bgr(img: Image.Image) -> np.ndarray:
    rgb = np.asarray(img.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _z_buffer_map(
    u: np.ndarray,
    v: np.ndarray,
    z: np.ndarray,
    height: int,
    width: int,
) -> np.ndarray:
    """Per-pixel minimum depth (closest positive Z along camera axis)."""
    ui = np.clip(np.round(u).astype(np.int32), 0, width - 1)
    vi = np.clip(np.round(v).astype(np.int32), 0, height - 1)
    flat = vi * width + ui
    order = np.argsort(-z)
    depth_flat = np.full(height * width, np.inf, dtype=np.float64)
    for i in order:
        depth_flat[flat[i]] = z[i]
    depth = depth_flat.reshape(height, width)
    depth[depth == np.inf] = np.nan
    return depth


def _encode_depth_16u(depth_m: np.ndarray, z_near: float, z_far: float) -> np.ndarray:
    out = np.zeros(depth_m.shape, dtype=np.uint16)
    valid = np.isfinite(depth_m)
    norm = (depth_m[valid] - z_near) / (z_far - z_near)
    norm = np.clip(norm, 0.0, 1.0)
    out[valid] = (norm * 65535.0).astype(np.uint16)
    return out


def _caption(camera_name: str, z_near: float, z_far: float, density: str) -> str:
    return (
        f"{TRIGGER}, forward-facing pinhole view ({camera_name}), "
        f"depth-coded LiDAR range image projected to camera, "
        f"normalized depth {z_near:.1f}m–{z_far:.1f}m, automotive scene, {density} point density."
    )


def build_pairs(
    sequence_dir: Path,
    camera_name: str,
    out_dir: Path,
    max_frames: int | None,
    lidar_sensor: int,
    z_near_fixed: float | None,
    z_far_fixed: float | None,
    lidar_ext: str = "auto",
) -> None:
    lidar_dir = sequence_dir / "lidar"
    ext = _resolve_lidar_extension(lidar_dir, lidar_ext)
    _apply_pandaset_lidar_file_extension(ext)
    seq = Sequence(str(sequence_dir))
    seq.lidar.set_sensor(lidar_sensor)
    seq.load_lidar()
    n_lidar_clouds = len(seq.lidar.data)
    if n_lidar_clouds == 0:
        raise SystemExit(
            f"No LiDAR frames in {sequence_dir / 'lidar'} (expected *.pkl.gz or *.pkl; using extension '{ext}'). "
            "Metadata-only trees have timestamps but no point clouds. "
            "Download full PandaSet sensor data or pass --lidar-ext pkl / pkl.gz, then run: python tools/verify_pandaset_assets.py"
        )

    if camera_name not in seq.camera:
        raise SystemExit(f"Unknown camera {camera_name!r}. Available: {list(seq.camera.keys())}")
    cam = seq.camera[camera_name]
    cam.load()
    n_cam_img = len(cam.data)
    if n_cam_img == 0:
        raise SystemExit(
            f"No camera images in {sequence_dir / 'camera' / camera_name} (expected *.jpg). "
            "Run: python tools/verify_pandaset_assets.py"
        )

    n_cam = min(len(cam.timestamps), n_cam_img)
    lidar_ts = seq.lidar.timestamps
    if not lidar_ts:
        raise SystemExit(f"No LiDAR timestamps in {sequence_dir / 'lidar' / 'timestamps.json'}")
    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir = out_dir / KOHYA_SUBSET_DIR
    cond_dir = out_dir / "conditioning"
    meta_dir = out_dir / "meta"
    img_dir.mkdir(exist_ok=True)
    cond_dir.mkdir(exist_ok=True)
    meta_dir.mkdir(exist_ok=True)

    manifest_path = out_dir / "pairs_manifest.csv"
    rows: list[dict[str, str]] = []

    count = 0
    for ci in range(n_cam):
        if max_frames is not None and count >= max_frames:
            break
        t = cam.timestamps[ci]
        li = _nearest_index(lidar_ts, t)
        if li < 0 or li >= n_lidar_clouds:
            continue
        if abs(lidar_ts[li] - t) > 0.15:
            continue

        pts = seq.lidar[li][["x", "y", "z"]].values.astype(np.float64)
        if pts.size == 0:
            continue

        pose = cam.poses[ci]
        pil_img = cam.data[ci]
        intr = cam.intrinsics
        w0, h0 = pil_img.size

        pts2d, pts3d_cam, _ = project_points(pts, pil_img, pose, intr, filter_outliers=True)
        if pts2d.shape[0] < 100:
            continue

        z = pts3d_cam[:, 2].astype(np.float64)
        u, v = pts2d[:, 0], pts2d[:, 1]
        depth = _z_buffer_map(u, v, z, h0, w0)
        valid = np.isfinite(depth)
        if not np.any(valid):
            continue

        zs = depth[valid]
        if z_near_fixed is not None and z_far_fixed is not None:
            z_near, z_far = z_near_fixed, z_far_fixed
        else:
            z_near = float(np.percentile(zs, 1))
            z_far = float(np.percentile(zs, 99))
            if z_far <= z_near + 0.5:
                z_near = float(zs.min())
                z_far = float(zs.max()) + 1.0

        depth_u16 = _encode_depth_16u(depth, z_near, z_far)

        bgr = _pil_to_bgr(pil_img)
        depth_bgr = cv2.cvtColor(depth_u16, cv2.COLOR_GRAY2BGR)
        bgr_r = cv2.resize(bgr, (OUT_SIZE, OUT_SIZE), interpolation=cv2.INTER_AREA)
        depth_r = cv2.resize(depth_bgr, (OUT_SIZE, OUT_SIZE), interpolation=cv2.INTER_NEAREST)

        stem = f"{sequence_dir.name}_{camera_name}_{ci:05d}"
        depth_path = img_dir / f"{stem}_depth.png"
        rgb_path = cond_dir / f"{stem}_rgb.png"
        caption_path = img_dir / f"{stem}_depth.txt"
        meta_path = meta_dir / f"{stem}_depth.json"

        cv2.imwrite(str(depth_path), depth_r)
        cv2.imwrite(str(rgb_path), bgr_r)

        density = "high" if pts2d.shape[0] > 50_000 else "medium"
        cap = _caption(camera_name, z_near, z_far, density)
        caption_path.write_text(cap, encoding="utf-8")

        scale_x = OUT_SIZE / float(w0)
        scale_y = OUT_SIZE / float(h0)
        fx_r = intr.fx * scale_x
        fy_r = intr.fy * scale_y
        cx_r = intr.cx * scale_x
        cy_r = intr.cy * scale_y

        meta = {
            "encoding": "depth_png16u_linear",
            "z_near_m": z_near,
            "z_far_m": z_far,
            "width": OUT_SIZE,
            "height": OUT_SIZE,
            "fx": fx_r,
            "fy": fy_r,
            "cx": cx_r,
            "cy": cy_r,
            "trigger": TRIGGER,
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

        rows.append(
            {
                "id": stem,
                "rgb_path": str(rgb_path.as_posix()),
                "depth_path": str(depth_path.as_posix()),
                "caption_path": str(caption_path.as_posix()),
                "meta_path": str(meta_path.as_posix()),
                "caption": cap,
            }
        )
        count += 1

    if not rows:
        print(
            "No pairs written. Need lidar/*.pkl.gz or *.pkl and aligned timestamps; run tools/verify_pandaset_assets.py.",
            file=sys.stderr,
        )
        return

    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"Wrote {count} pairs under {out_dir}")
    print(f"Manifest: {manifest_path}")


def main() -> None:
    p = argparse.ArgumentParser(description="PandaSet RGB / depth projection pairs for LoRA")
    p.add_argument("--sequence", type=Path, required=True, help="PandaSet sequence directory (e.g. data/001)")
    p.add_argument("--camera", type=str, default="front_camera")
    p.add_argument("--out", type=Path, default=Path("dataset/lora_pairs"))
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument("--lidar-sensor", type=int, default=0, help="0=360 mechanical, 1=forward LiDAR")
    p.add_argument(
        "--lidar-ext",
        type=str,
        default="auto",
        choices=("auto", "pkl", "pkl.gz"),
        help="LiDAR file suffix (devkit defaults to .pkl.gz; use pkl for uncompressed pickles).",
    )
    p.add_argument("--z-near", type=float, default=None, help="Fixed near plane (m); default from percentiles")
    p.add_argument("--z-far", type=float, default=None, help="Fixed far plane (m); default from percentiles")
    args = p.parse_args()

    if args.z_near is not None and args.z_far is not None:
        zn, zf = args.z_near, args.z_far
    elif args.z_near is None and args.z_far is None:
        zn, zf = None, None
    else:
        raise SystemExit("Provide both --z-near and --z-far or neither.")

    build_pairs(
        args.sequence.resolve(),
        args.camera,
        args.out.resolve(),
        args.max_frames,
        args.lidar_sensor,
        zn,
        zf,
        args.lidar_ext,
    )


if __name__ == "__main__":
    main()
