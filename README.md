# Ideogram 4.6 Magic Prompt with llama.cpp on Intel Arc Battlemage

In ComfyUI on an Arc B580 the Ideogram 4.6 Magic Prompt runs at **0.1-0.4 tokens/s**, so one caption takes the better part of an hour. This small tool gets **42 tokens/s** on the same card, about 30 seconds per caption.

**Drawing is not the problem.** Ideogram 4.6 itself draws fine on Arc with the official files. Only the optional Magic Prompt step, the language model that turns a short idea into a detailed caption, is slow. If you write your own detailed prompts, you do not need this.

It lets [llama.cpp](https://github.com/ggml-org/llama.cpp) write the caption, unloads it, and then draws in ComfyUI. ComfyUI is not modified, and no compiler or Linux is needed.

> **Experimental Linux and Docker version.** GitHub builds this image and checks that the programs start, but nobody has drawn a picture with it on a real Arc GPU yet. If you try it, please open an issue and tell how it went. The tested Windows version is in the [main](https://github.com/survivor-os/ideogram-magic-prompt-llama-cpp-battlemage) branch.

## Docker on Linux

You need a Linux PC with an Intel Arc GPU (for Battlemage I would take kernel 6.12 or newer), Docker with Compose, and about 40 GB of free disk space plus the models.

1. Get this branch and make the folders:

   ```bash
   git clone -b linux-docker https://github.com/survivor-os/ideogram-magic-prompt-llama-cpp-battlemage.git
   cd ideogram-magic-prompt-llama-cpp-battlemage
   mkdir -p models/{diffusion_models,text_encoders,vae,loras} output data
   ```

2. Put the models from the table below into `models`. Use the official `.safetensors` diffusion model: the image does not contain the ComfyUI-GGUF node.
3. Build the image and run setup once. The options after `--comfy-args` are for 12 GB cards:

   ```bash
   docker compose build
   docker compose run --rm magic setup --comfy /comfyui --llama /opt/llama --comfy-args --reserve-vram 7.5 --cache-none --disable-pinned-memory
   ```

4. Draw. Pictures appear in `output`:

   ```bash
   docker compose run --rm magic draw "your prompt"
   ```

If the GPU is not found, check that it is visible inside the container:

```bash
docker compose run --rm --entrypoint vulkaninfo magic --summary
docker compose run --rm --entrypoint python magic -c "import torch; print(torch.xpu.is_available())"
```

The container runs as root, so the files in `output` and `data` belong to root. The image downloads ComfyUI, PyTorch, llama.cpp and Intel's drivers from their own pages. This is not meant for Docker Desktop on Windows: use the main branch there.

The rest of this page describes the Windows version.

## What you need

- Windows and an Intel Arc GPU with 12 GB of VRAM or more. Only a B580 was tested.
- [ComfyUI portable for Intel](https://github.com/Comfy-Org/ComfyUI/releases/latest) with Ideogram 4.6 support (tested with 0.50.0).
- [llama.cpp](https://github.com/ggml-org/llama.cpp/releases), the `win-vulkan-x64` zip, unpacked anywhere (tested with b13079).
- 25 GB of free disk space during setup, 8 GB afterwards.
- These models in ComfyUI's `models` folder. You probably have most of them already:

| File | Folder | From |
|---|---|---|
| Ideogram 4.6 diffusion model | `diffusion_models` | [ideogram-ai](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy) |
| `qwen3vl_8b_w4a8.safetensors` | `text_encoders` | [Comfy-Org](https://huggingface.co/Comfy-Org/Qwen3-VL/tree/main/text_encoders) |
| `flux2-vae.safetensors` | `vae` | [ideogram-ai](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy) |
| `qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors` | `loras` | [ideogram-ai](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy) |

The ideogram-ai page asks you to log in and accept its licence first. Exact versions and sizes are in [REQUIREMENTS.md](REQUIREMENTS.md).

## Setup

Download this repository, open a terminal in its folder and use ComfyUI's own Python. Change the two paths to yours:

```powershell
$py = "C:\ComfyUI_windows_portable\python_embeded\python.exe"
& $py -m pip install gguf
& $py -s magic.py setup --comfy "C:\ComfyUI_windows_portable" --llama "C:\llama.cpp"
```

Setup lists anything that is missing and where to get it. Then it merges the LoRA into the language model once, which takes a few minutes, and remembers your paths in `config.json`.

**On a 12 GB card**, add these ComfyUI options at the end of the setup command. This is what the B580 was tested with:

```
--comfy-args --reserve-vram 7.5 --cache-none --disable-pinned-memory
```

## Use

```powershell
& $py -s magic.py draw "your prompt, photo"
& $py -s magic.py draw "your prompt" --size 1088x1920 --seed 5
& $py -s magic.py caption "your prompt"    # only the text, to paste into ComfyUI
& $py -s magic.py                                          # asks for prompts one after another
```

Pictures go to ComfyUI's output folder. If ComfyUI is already open, the tool uses it. Otherwise it starts ComfyUI and closes it at the end. Name the style you want ("photo", "oil painting"), or Magic Prompt picks one itself.

## Without building anything

[dmenor](https://huggingface.co/dmenor/Ideogram-4.6-magic-prompt-lora-GGUF) published the LoRA as a GGUF that llama.cpp loads on top of a normal Qwen3-VL-8B-Instruct GGUF. If you have both files, setup skips the build:

```powershell
& $py -s magic.py setup --comfy "..." --llama "..." --gguf Qwen3VL-8B-Instruct-Q8_0.gguf --lora ideogram-4.6-magic-prompt-lora-F16.gguf
```

I tested this mode with files I converted myself, not with these exact downloads.

## GGUF diffusion models

The original ComfyUI-GGUF node does not know Ideogram yet ([#460](https://github.com/city96/ComfyUI-GGUF/pull/460)). Either use the official int8 `.safetensors` model, which needs no edits, or add `"ideogram"` to `IMG_ARCH_LIST` in `custom_nodes/ComfyUI-GGUF/loader.py`. Both draw at the same speed on the B580, about 9.1 s per step at 2048x2048. Most tests here used a Q6_K GGUF with that edit.

## Why ComfyUI is slow here

Measured layer by layer with `qwen3vl_8b_w4a8`:

- `lm_head` is stored as int8 ConvRot and is unpacked again for **every token**: 1.6 s and 4.6 GB of extra VRAM, which overflows a 12 GB card.
- All other layers are unpacked for every token too. ComfyUI turns int8 math off on Intel GPUs (`supports_int8_compute`, [#18615](https://github.com/Comfy-Org/ComfyUI/issues/18615)), and its fast fp8 path is for NVIDIA only.

| Setup | tokens/s |
|---|---|
| ComfyUI, w4a8 | 0.1-0.38 |
| ComfyUI, int8 with `lm_head` in bf16 | 2.3 |
| ComfyUI, fp8 with `lm_head` in bf16 | 3.5 |
| the int8 one with int8 math forced on (60 tokens only) | 6.3 |
| **llama.cpp Vulkan, Q8_0 (this tool)** | **42** |
| llama.cpp SYCL, Q8_0 | 48, but 78 s to load |
| llama.cpp Vulkan, Q4_K_M | 68, dropped the text of a sign in 1 of 3 captions |

Arc B580 12 GB, i5-12400, 32 GB RAM, Windows 11, PyTorch 2.14.1+xpu. One PC and a few runs each, so expect some difference. Every run, including the failed ones, is in [BENCHMARKS.md](BENCHMARKS.md).

## If something goes wrong

- **"did not start"**: read the end of `llama.log` or `comfyui.log` in this folder.
- **llama.cpp picks the wrong GPU**: run `llama-server --list-devices` and add `--device Vulkan0` (or the right name) to setup, before `--comfy-args`.
- **Everything is slow**: close games and other AI programs. The language model needs about 9 GB of VRAM.
- **Models are in another folder**: add `--models "D:\models"` to setup, and make sure ComfyUI itself sees that folder.

Only text-to-image works. Editing with reference images does not.

## Licence

The code is MIT. No model weights are included. The models have their own licences, and Ideogram 4.6 is non-commercial. The language model that setup builds contains Ideogram's LoRA, so read their terms before you share it.

Written and tested with the help of Claude (AI).
