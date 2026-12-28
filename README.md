# Ideogram 4.6 Magic Prompt with llama.cpp on Intel Arc Battlemage

Magic Prompt turns a short idea into the long caption Ideogram 4.6 likes. In ComfyUI on my Arc B580 it writes 0.1-0.4 tokens per second, so one caption takes an hour or more. With this script it writes 42, about 30 seconds per caption.

The script runs the language model in [llama.cpp](https://github.com/ggml-org/llama.cpp), closes it, and draws the picture in ComfyUI. It does not change ComfyUI.

Drawing itself already works fine on Arc. If you write your own detailed prompts, you don't need this.

## Docker on Linux (experimental)

GitHub builds this image and checks that the programs start. Nobody has drawn a picture with it on a real Arc GPU yet. If you try it, please open an issue and say how it went. The tested Windows version is in the [main](https://github.com/survivor-os/ideogram-magic-prompt-llama-cpp-battlemage) branch.

You need a Linux PC with an Intel Arc GPU, Docker with Compose, and about 40 GB of free disk space plus the models. Battlemage needs a recent kernel; I would start with 6.12 or newer.

```bash
git clone -b linux-docker https://github.com/survivor-os/ideogram-magic-prompt-llama-cpp-battlemage.git
cd ideogram-magic-prompt-llama-cpp-battlemage
mkdir -p models/{diffusion_models,text_encoders,vae,loras} output data
```

Put the four files from the table below into `models`. GGUF diffusion models don't work here, because the image has no ComfyUI-GGUF node. Then build the image, run setup once and draw:

```bash
docker compose build
docker compose run --rm magic setup --comfy /comfyui --llama /opt/llama --comfy-args --reserve-vram 7.5 --cache-none --disable-pinned-memory
docker compose run --rm magic draw "your prompt"
```

Pictures appear in `output`. The container runs as root, so the files belong to root.

To check that the container sees the GPU:

```bash
docker compose run --rm --entrypoint vulkaninfo magic --summary
docker compose run --rm --entrypoint python magic -c "import torch; print(torch.xpu.is_available())"
```

Docker Desktop on Windows is not supported. The rest of this page is about Windows.

## What you need

- Windows and an Intel Arc GPU with at least 12 GB of VRAM. I only have a B580.
- [ComfyUI portable for Intel](https://github.com/Comfy-Org/ComfyUI/releases/latest), 0.50.0 or newer.
- [llama.cpp](https://github.com/ggml-org/llama.cpp/releases), the `win-vulkan-x64` zip, unpacked anywhere.
- 25 GB of free disk space for setup. 8 GB stay in use.
- These files in ComfyUI's `models` folder:

| File | Folder | From |
|---|---|---|
| `ideogram_4.6_int8_convrot.safetensors` | `diffusion_models` | [ideogram-ai](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy) |
| `flux2-vae.safetensors` | `vae` | same page |
| `qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors` | `loras` | same page |
| `qwen3vl_8b_w4a8.safetensors` | `text_encoders` | [Comfy-Org](https://huggingface.co/Comfy-Org/Qwen3-VL/tree/main/text_encoders) |

The ideogram-ai page asks you to log in and accept a licence. Exact versions are in [REQUIREMENTS.md](REQUIREMENTS.md).

## Setup

Download this repository and open PowerShell in its folder. Change the two paths to yours:

```powershell
$py = "C:\ComfyUI_windows_portable\python_embeded\python.exe"
& $py -m pip install gguf
& $py -s magic.py setup --comfy "C:\ComfyUI_windows_portable" --llama "C:\llama.cpp" --comfy-args --reserve-vram 7.5 --cache-none --disable-pinned-memory
```

If a file is missing, setup tells you which one and where to get it. Then it merges the LoRA into the language model, which takes a few minutes and happens once.

The options after `--comfy-args` go to ComfyUI. These are for a 12 GB card. With more VRAM you may not need them.

## Use

```powershell
& $py -s magic.py draw "your prompt, photo"
& $py -s magic.py draw "your prompt" --size 1088x1920 --seed 5
& $py -s magic.py caption "your prompt"
& $py -s magic.py
```

`caption` only prints the text, so you can paste it into your own ComfyUI graph. Without a command the script asks for prompts one after another.

Say which style you want ("photo", "oil painting"), otherwise Magic Prompt picks one. Pictures go to ComfyUI's output folder. Editing with reference images is not supported.

## Skipping the build

[dmenor](https://huggingface.co/dmenor/Ideogram-4.6-magic-prompt-lora-GGUF) published the LoRA as a GGUF. With that file and a normal Qwen3-VL-8B-Instruct GGUF there is nothing to build:

```powershell
& $py -s magic.py setup --comfy "..." --llama "..." --gguf Qwen3VL-8B-Instruct-Q8_0.gguf --lora ideogram-4.6-magic-prompt-lora-F16.gguf
```

I tested this mode with files I converted myself, not with these downloads.

## GGUF diffusion models

The ComfyUI-GGUF node doesn't know Ideogram yet ([#460](https://github.com/city96/ComfyUI-GGUF/pull/460)). To use a GGUF diffusion model, add `"ideogram"` to `IMG_ARCH_LIST` in `custom_nodes/ComfyUI-GGUF/loader.py`. The int8 file from the table needs no edits and draws just as fast.

## Why it is slow in ComfyUI

The text encoder is stored compressed, and on Intel ComfyUI unpacks it again for every token. The worst part is the output layer, `lm_head`: 1.6 seconds and 4.6 GB of extra VRAM per token, which doesn't fit on a 12 GB card. ComfyUI could calculate with the compressed int8 weights directly, but it switches that off for all Intel GPUs ([#18615](https://github.com/Comfy-Org/ComfyUI/issues/18615)).

| Setup | tokens/s |
|---|---|
| ComfyUI, original encoder | 0.1-0.38 |
| ComfyUI, encoder converted to int8, `lm_head` unpacked | 2.3 |
| ComfyUI, encoder converted to fp8, `lm_head` unpacked | 3.5 |
| ComfyUI, the int8 one with int8 math switched on | 6.3 |
| llama.cpp Vulkan, Q8_0 (this script) | 42 |
| llama.cpp Vulkan, Q4_K_M | 68 |

Q4 lost the text of a sign in one of three captions, so the script uses Q8. This is one PC and a few runs each. All of them, including the failed ones, are in [BENCHMARKS.md](BENCHMARKS.md).

## Problems

- "did not start": the reason is at the end of `llama.log` or `comfyui.log`.
- llama.cpp uses the wrong GPU: run `llama-server --list-devices` and add for example `--device Vulkan0` to setup, before `--comfy-args`.
- Everything is slow: close games and other AI programs. The language model needs about 9 GB of VRAM.
- Your models are in another folder: add `--models "D:\models"` to setup, before `--comfy-args`. ComfyUI has to know that folder too.

## Licence

The code is MIT. The models are not included and have their own licences; Ideogram 4.6 is non-commercial. The language model you build contains Ideogram's LoRA, so read their terms before sharing it.

I made this with the help of Claude (AI).
