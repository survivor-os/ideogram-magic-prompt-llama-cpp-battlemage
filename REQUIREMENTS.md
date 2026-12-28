# Requirements

"Tested" is the exact setup from [BENCHMARKS.md](BENCHMARKS.md). "Should work" is my expectation, nobody has confirmed it yet.

## Hardware

| | Tested | Should work |
|---|---|---|
| GPU | Intel Arc B580 12 GB (Battlemage) | other GPUs with 12 GB or more that ComfyUI and llama.cpp Vulkan support |
| Free VRAM for the caption | about 9 GB | |
| RAM | 32 GB | less was not tried |
| Free disk space | 25 GB during setup, 8 GB afterwards, plus the models below | |

## Software

| | Tested | Where |
|---|---|---|
| Windows | 11 | |
| Intel graphics driver | 32.0.101.9261 | Intel's site |
| ComfyUI portable for Intel | 0.50.0, needs Ideogram 4.6 support | [releases](https://github.com/Comfy-Org/ComfyUI/releases) |
| llama.cpp, `win-vulkan-x64` | b13079 | [releases](https://github.com/ggml-org/llama.cpp/releases) |
| ComfyUI-GGUF | only for a `.gguf` diffusion model, and it needs a small edit, see the [README](README.md#gguf-diffusion-models) | [city96/ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF) |

## Python packages

ComfyUI's own Python already has everything except possibly `gguf`:

| Package | Tested | Needed for |
|---|---|---|
| `gguf` | 0.19.0 | building the language model |
| `torch` | 2.14.1+xpu | building the language model |
| `safetensors` | 0.8.0 | building the language model |
| `comfy-kitchen` | 0.2.45 | reading the packed text encoder |
| `numpy` | any version ComfyUI installs | building the language model |

`draw` and `caption` themselves use only the Python standard library (Python 3.8 or newer).

## Models

| File | Size | Notes |
|---|---|---|
| Ideogram 4.6 diffusion model | 7.4 GB as Q6_K GGUF (tested), 8.9 GB as the official int8 file (not tested) | non-commercial licence, login required |
| `qwen3vl_8b_w4a8.safetensors` | 5.9 GB | Apache 2.0 |
| `flux2-vae.safetensors` | 0.3 GB | from the Ideogram page |
| Magic Prompt LoRA | 0.8 GB | from the Ideogram page, only needed once, for setup |

Links and folders are in the [README](README.md#what-you-need).
