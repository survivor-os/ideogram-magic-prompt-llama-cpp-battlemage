# Requirements

These are the versions I tested. Others may work.

| | Tested |
|---|---|
| GPU | Intel Arc B580 12 GB, driver 32.0.101.9261 |
| RAM | 32 GB |
| Windows | 11 |
| ComfyUI portable for Intel | 0.50.0. It must support Ideogram 4.6 |
| llama.cpp | b13079, `win-vulkan-x64` |

The caption step needs about 9 GB of free VRAM. Setup needs 25 GB of free disk space.

## Python packages

Only setup needs packages, and ComfyUI's own Python has them all except `gguf`:

- `gguf` 0.19.0
- `torch` 2.14.1+xpu
- `safetensors` 0.8.0
- `comfy-kitchen` 0.2.45
- `numpy`

## Model sizes

| File | Size |
|---|---|
| `ideogram_4.6_int8_convrot.safetensors` | 8.9 GB |
| or Ideogram 4.6 Q6_K GGUF | 7.4 GB |
| `qwen3vl_8b_w4a8.safetensors` | 5.9 GB |
| Magic Prompt LoRA, only needed for setup | 0.8 GB |
| `flux2-vae.safetensors` | 0.3 GB |

Download links are in the [README](README.md#what-you-need).
