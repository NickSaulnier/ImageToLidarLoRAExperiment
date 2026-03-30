# Example: Kohya sd-scripts SDXL LoRA (rank 64, alpha 32) on depth targets.
# 1. Clone sd-scripts: https://github.com/kohya-ss/sd-scripts
# 2. Place SDXL base weights at $SdxlBase (safetensors).
# 3. Run from sd-scripts repo root, or set $SdScriptsRoot to that folder.
# Uses sdxl_train_network.py (not train_network.py — that loader is SD 1.x/2.x only).
#
# train_data_dir must be the PARENT of Kohya subset folders named "{repeats}_name"
# (e.g. dataset/lora_pairs/10_pcscan/*.png). Do not point at 10_pcscan itself.

param(
    [string] $SdScriptsRoot = "../../sd-scripts",
    [string] $SdxlBase = "./models/sd_xl_base_1.0.safetensors",
    [string] $TrainDataDir = "",
    [string] $OutDir = "../output/lora_pcs_scan_sdxl"
)

$ErrorActionPreference = "Stop"
if (-not $TrainDataDir) {
    $TrainDataDir = Join-Path (Resolve-Path (Join-Path $PSScriptRoot "..")) "dataset\lora_pairs"
}
$SdScriptsResolved = (Resolve-Path $SdScriptsRoot).Path
Push-Location $SdScriptsResolved

$modelExists = Test-Path -LiteralPath $SdxlBase

# Local file must exist; otherwise Kohya raises ValueError (not a HF repo id either).
if ($modelExists -eq $false -and $SdxlBase -match '\.(safetensors|ckpt)$') {
    $absTried = [System.IO.Path]::GetFullPath((Join-Path (Get-Location).Path $SdxlBase))
    $hint = @"
SDXL base checkpoint not found at:
  $absTried

Download SDXL 1.0 base weights (e.g. sd_xl_base_1.0.safetensors) into:
  $(Join-Path $SdScriptsResolved 'models')

Or pass a Hugging Face model id if your sd-scripts build supports it, e.g.:
  .\train_sdxl_lora.ps1 -SdxlBase 'stabilityai/stable-diffusion-xl-base-1.0'
"@
    Pop-Location
    Write-Error $hint
    exit 1
}

# Do not pass --enable_bucket=False: train_network uses store_true; omit flag to disable bucketing.
accelerate launch --num_cpu_threads_per_process=2 ./sdxl_train_network.py `
    --pretrained_model_name_or_path=$SdxlBase `
    --train_data_dir=$TrainDataDir `
    --output_dir=$OutDir `
    --output_name="pc_scan_data_sdxl_lora" `
    --save_model_as=safetensors `
    --prior_loss_weight=1.0 `
    --max_train_epochs=2 `
    --resolution="1024,1024" `
    --train_batch_size=1 `
    --learning_rate=4e-4 `
    --lr_scheduler="cosine_with_restarts" `
    --lr_scheduler_num_cycles=2 `
    --network_module=networks.lora `
    --network_dim=64 `
    --network_alpha=32 `
    --mixed_precision="fp16" `
    --save_every_n_epochs=2 `
    --seed=42 `
    --caption_extension=".txt" `
    --logging_dir="../logs/kohya_pcs_scan"

Pop-Location
