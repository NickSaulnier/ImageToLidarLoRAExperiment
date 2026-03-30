# imageToLidar

Research and tooling to connect **camera RGB**, **depth-coded “scan” images**, and **3D point clouds** in an automotive / digital-twin style pipeline. The main idea is:

1. **Build training pairs**: real (PandaSet) or synthetic scenes where each sample has a normal RGB view and a matching **depth map** derived from LiDAR (or synthetic geometry), plus text captions.
2. **Train a LoRA** on **Stable Diffusion XL** (via [Kohya sd-scripts](https://github.com/kohya-ss/sd-scripts)) so the model learns a consistent visual style and trigger for “PC-SCAN-DATA” depth-style targets.
3. **Invert depth back to 3D** with a small **C++** tool that reads the same 16-bit PNG + JSON metadata contract and writes a **PLY** point cloud (with optional statistical outlier removal).

This repo is **not** a single installable package; it is a **workspace** of scripts, dataset conventions, training helpers, and a C++ utility you wire to your own data paths and GPU environment.

---

## What gets produced

| Artifact | Role |
|----------|------|
| `*_rgb.png` (or similar) | Conditioning / “camera” image |
| `*_depth.png` | 16-bit grayscale depth map (linear encoding; see below) |
| `*_depth.txt` | Kohya caption (includes trigger **PC-SCAN-DATA**) |
| `meta/*_depth.json` | `z_near_m`, `z_far_m`, intrinsics `fx,fy,cx,cy`, size — used by `image_to_ply` |
| `10_pcscan/` folder | Kohya DreamBooth subset: repeats prefix `10_` + token folder name |

**Kohya layout rule:** `train_data_dir` must be the **parent** of folders named `{repeats}_{name}` (e.g. `dataset/lora_pairs/10_pcscan/`). Do **not** set `train_data_dir` to `10_pcscan` itself.

---

## Repository layout

```
imageToLidar/
├── data/                    # PandaSet sequences (you download; see ATTRIBUTION)
├── dataset/                 # Example / default outputs (lora_pairs, synthetic_pairs, …)
├── training/                # Kohya SDXL launcher + TOML example
├── tools/
│   ├── dataset_pandaset_pairs.py
│   ├── verify_pandaset_assets.py
│   └── dataset_synthetic_blender/   # CV, Blender, EXR→PNG, optional pyrender
├── cpp/image_to_ply/        # OpenCV + PCL → PLY
├── requirements.txt
└── README.md
```

---

## Depth encoding contract

Exporters and `image_to_ply` agree on:

- **16-bit unsigned** PNG; invalid pixels are **0** (no point).
- **Linear depth in meters:**  
  `depth_m = z_near_m + (pixel / 65535.0) * (z_far_m - z_near_m)`  
  (see `cpp/image_to_ply/ENCODING.txt` for full detail and back-projection.)

Keep **`z_near_m` / `z_far_m` / intrinsics** in the sidecar JSON in sync with the PNG resolution.

---

## Python environment

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**PandaSet real data** additionally needs the **Scale AI devkit** (not the PyPI package named `pandaset`):

```bash
pip install "git+https://github.com/scaleapi/pandaset-devkit.git#subdirectory=python"
```

Optional:

- **Blender EXR post-processing:** `pip install OpenEXR`
- **pyrender path (GPU/display):** see comments in `requirements.txt`

---

## Workflow A — PandaSet (real RGB + projected LiDAR depth)

1. **License & data:** Read `data/ATTRIBUTION.txt`. Download full sequences from [pandaset.org](https://pandaset.org/) (you need **LiDAR pickles** and **camera JPEGs**, not metadata-only trees).

2. **Verify assets:**

   ```bash
   python tools/verify_pandaset_assets.py data/001
   python tools/verify_pandaset_assets.py data --all-sequences
   ```

3. **Build LoRA pairs** (1024×1024, writes under `out/10_pcscan/` + `meta/` + manifest):

   ```bash
   python tools/dataset_pandaset_pairs.py --sequence data/001 --camera front_camera ^
     --out dataset/lora_pairs --max-frames 60 --lidar-sensor 0
   ```

   Useful flags:

   - `--lidar-ext auto|pkl|pkl.gz` — devkit defaults to `.pkl.gz`; some trees use `.pkl`.
   - `--z-near` / `--z-far` — fix depth range in meters (must pass **both** or **neither**); otherwise percentiles are used.

---

## Workflow B — Synthetic pairs (no PandaSet)

### B1 — OpenCV only (headless-friendly)

```bash
python tools/dataset_synthetic_blender/cv_synthetic_pairs.py --out dataset/synthetic_pairs --count 64
```

Produces the same folder pattern (`10_pcscan/`, `meta/`, captions with **PC-SCAN-DATA**).

### B2 — Blender + EXR

1. Run in Blender (see script header for version notes):

   ```text
   blender --background --python tools/dataset_synthetic_blender/blender_render_pairs.py
   ```

   Output root defaults to `synthetic_blender_out/` (override with env `BLENDER_SYNTH_OUT`).

2. Convert EXR depth to the shared PNG + JSON contract:

   ```bash
   python tools/dataset_synthetic_blender/exr_depth_to_png.py synthetic_blender_out/frame_0000
   ```

   If your EXR uses a non-default channel, the script supports picking the depth channel (see `exr_depth_to_png.py` usage in-file).

### B3 — pyrender (optional)

See `tools/dataset_synthetic_blender/pyrender_pairs.py` if you use that stack; layout should match the other exporters.

---

## Workflow C — Train SDXL LoRA (Kohya sd-scripts)

1. Clone **[kohya-ss/sd-scripts](https://github.com/kohya-ss/sd-scripts)** and install its `venv` / dependencies per upstream docs.

2. Place **SDXL base** weights (e.g. `sd_xl_base_1.0.safetensors`) under `sd-scripts/models/` or pass an absolute path / supported Hugging Face id.

3. **Important:** For SDXL you must use **`sdxl_train_network.py`**, not `train_network.py`. The latter loads SD 1.x/2.x checkpoints only and will fail with massive missing UNet keys if you point it at SDXL weights.

### Windows launcher (this repo)

From `training/`:

```powershell
.\train_sdxl_lora.ps1
```

Parameters (defaults shown in the script):

- `-SdScriptsRoot` — path to your `sd-scripts` clone (default `../../sd-scripts` relative to `training/`).
- `-SdxlBase` — `./models/sd_xl_base_1.0.safetensors` relative to `sd-scripts` after `cd`.
- `-TrainDataDir` — parent of `10_pcscan` (default: repo `dataset\lora_pairs`).
- `-OutDir` — LoRA output (default `../output/lora_pcs_scan_sdxl` relative to `sd-scripts`).

### TOML example

`training/kohya_sdxl_depth_lora.toml` mirrors the same hyperparameters; run from **inside** `sd-scripts` with paths adjusted to your machine:

```text
accelerate launch sdxl_train_network.py --config_file path/to/kohya_sdxl_depth_lora.toml
```

Sample prompts in the TOML use the same **PC-SCAN-DATA** wording as the dataset captions.

### Optional second pass — FLUX

See `training/fluxgym_notes.txt` for high-level notes (this repo does not vendor FluxGym).

---

## Workflow D — Depth PNG → PLY (`image_to_ply`)

Build (example with vcpkg; adjust triplet and toolchain):

```bash
cmake -S cpp/image_to_ply -B cpp/image_to_ply/build -DCMAKE_TOOLCHAIN_FILE=<vcpkg>/scripts/buildsystems/vcpkg.cmake
cmake --build cpp/image_to_ply/build --config Release
```

Dependencies: **OpenCV**, **PCL** (see `cpp/image_to_ply/CMakeLists.txt` and `ENCODING.txt`).

Usage:

```text
image_to_ply --input <depth.png> --meta <meta.json> --out <cloud.ply> [--sor-mean-k 50] [--sor-stddev 1.0] [--skip-sor]
```

`meta.json` must include `z_near_m`, `z_far_m`, `fx`, `fy`, `cx`, `cy`, `width`, `height` as written by the Python exporters.

---

## Troubleshooting

| Symptom | Likely cause |
|---------|----------------|
| PandaSet script finds no pairs | Missing `lidar/*.pkl.gz` or `*.pkl`, or no camera JPEGs — run `verify_pandaset_assets.py`. |
| Kohya “No data found” | `train_data_dir` points at `10_pcscan` instead of its **parent**. |
| `pretrained_model_name_or_path` invalid | Wrong path relative to `sd-scripts`, or file not downloaded. |
| Huge `Missing key(s) in state_dict` for UNet | Using `train_network.py` with SDXL weights — use **`sdxl_train_network.py`**. |
| EXR → PNG looks empty / wrong | Pick the correct depth channel in `exr_depth_to_png.py` (e.g. `Y` vs `V`). |

---

## License and attribution

- **PandaSet:** This project may reference or store data under `data/` subject to **CC BY 4.0** and PandaSet terms. See `data/ATTRIBUTION.txt` and per-sequence `LICENSE.txt`. Keep attribution when publishing models or figures.
- **Blender script** in `tools/dataset_synthetic_blender/blender_render_pairs.py` is marked **MIT** in-file.
- Other repo code: treat as project-local unless you add your own `LICENSE`; confirm compliance for Kohya, Blender, and third-party weights you download separately.

---

## Summary

**imageToLidar** gives you a consistent path from **calibrated RGB + depth maps** (real or synthetic) → **SDXL LoRA training** (Kohya) → **point cloud export** (C++), with a single caption trigger and metadata contract so depth stays interpretable end-to-end.
