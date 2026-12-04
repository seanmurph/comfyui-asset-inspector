# ComfyUI Asset Inspector

A lightweight ComfyUI frontend extension (with **zero custom nodes**) that shows a hover popover over generated assets in the Library / Assets / Queue sidebar with quick generation details—no more opening workflows in a new tab just to compare settings.

## What it shows on hover
- **Model / UNET** & active **LoRAs** (including `LoraLoader`, `LoraLoaderModelOnly`, and `Power Lora Loader (rgthree)`)
- **Sampler details** (supports multi-pass workflows):
  - `KSampler` & `KSamplerAdvanced`
  - `ClownsharKSampler` / `SharkSampler` (RES4LYF) — including `eta`, `s_noise`, and `bongmath`
  - Modular graphs (`SamplerCustom` / `SamplerCustomAdvanced` + `BasicScheduler`, `CFGGuider`, `RandomNoise`, `KSamplerSelect`, `FluxGuidance`)
- **Steps, CFG, Sampler, Scheduler, Seed, Denoise, Resolution**
- **Positive prompt snippet** (toggleable in Settings)

## Fast over rented GPUs
Includes a tiny zero-dependency server route (`GET /asset-inspector/metadata`) that reads only PNG/WebP metadata chunks on the GPU host (skipping pixel payloads) and returns ~1 KB of JSON—so hovering over large images over WAN is near-instant. Falls back automatically to `/history` and client-side PNG parsing if needed.

## Installation

Clone into your ComfyUI `custom_nodes` directory (no `pip install` needed):

```bash
cd /path/to/ComfyUI/custom_nodes
git clone https://github.com/<your-username>/comfyui-asset-inspector.git
```

Restart ComfyUI and refresh your browser.

### Bootstrap Script Snippet
For rented GPU bootstrap scripts:

```bash
git clone https://github.com/<your-username>/comfyui-asset-inspector.git "$COMFY_DIR/custom_nodes/comfyui-asset-inspector"
```

## Settings
Open **ComfyUI Settings → Asset Inspector** to configure:
- **Enable Asset Hover Inspector** (default: `true`)
- **Hover delay (ms)** (default: `160ms`)
- **Show positive prompt snippet** (default: `true`)

## Running Tests

```bash
python3 -m unittest discover -s tests
```
