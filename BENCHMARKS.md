# Test runs

One PC, 28 December 2026. The failed runs are here too, because they show where the time goes.

- PC: Intel Arc B580 12 GB (driver 32.0.101.9261), i5-12400, 32 GB RAM, Windows 11.
- Software: ComfyUI 0.50.0, comfy-kitchen 0.2.45, PyTorch 2.14.1+xpu, llama.cpp b13079.
- Task: the two Magic Prompt steps for one short prompt at 1:1, temperature 0.7, top_k 20, top_p 0.8. The separate LoRA run and section 6 used another prompt at 1920x1088.

"VRAM" is dedicated memory for the whole system. "Shared" is what spilled into normal RAM; 0.2-0.3 GB of it is normal.

## 1. ComfyUI with the original w4a8 text encoder

| `--reserve-vram` | LoRA | max_length | s/token | VRAM / shared, GB |
|---|---|---|---|---|
| 7.5 | yes | 8192 | 2.6 | encoder mostly in RAM: 0.4 GB on the GPU, 5.6 GB offloaded |
| 1.5 | yes | 8192 | 9.5 | not recorded |
| 1.5 | no | 2048 | 6.4 | 11.8 / 1.9 |
| 1.5 | yes | 2048 | 9.5 | 11.7 / 2.9 |
| 4.5 | yes | 2048 | 6.4 | 11.7 / 1.9 |

These runs were stopped after 4-200 tokens. Giving the encoder more VRAM made it slower: it fits, but the temporary buffers do not.

## 2. Time per layer

Greedy decoding without the LoRA, `--reserve-vram 1.5`, 3 tokens for w4a8 and 7 for the others. Milliseconds per call, and the extra VRAM of one call.

| Layer | Calls per token | w4a8 | fp8 body, bf16 `lm_head` | int8 body, bf16 `lm_head` |
|---|---|---|---|---|
| `lm_head` | 1 | 1579 ms, +4.64 GB | not in the top 8 | not in the top 8 |
| `gate_proj`, `up_proj`, `down_proj` | 36 each | 13 ms, +0.75 GB | 2.2 ms, +0.19 GB | 3.3 ms, +0.38 GB |
| `q_proj`, `o_proj` | 36 each | 5 ms, +0.25 GB | 0.9 ms, +0.06 GB | 1.2 ms, +0.12 GB |
| `k_proj`, `v_proj` | 36 each | 1.7 ms, +0.06 GB | 0.3 ms, +0.02 GB | 0.4 ms, +0.03 GB |

An earlier fp8 file that still had the ConvRot `lm_head` ran at 8.4 s/token, so changing the body alone does not help.

## 3. ComfyUI with converted encoders and the LoRA

| Encoder | Result | tokens/s | VRAM / shared, GB |
|---|---|---|---|
| fp8, bf16 `lm_head` | full caption, 1217 tokens in 369 s including loading | 3.4-3.5 | 11.7 / 0.2-0.3 |
| int8, bf16 `lm_head` | first step 2.24 tokens/s, then the second step ran out of VRAM: 62 s per token, stopped | 2.24 | 11.7 / 0.5 |

Short test, 60 tokens, greedy:

| Encoder | `supports_int8_compute` | tokens/s | Peak PyTorch memory |
|---|---|---|---|
| int8 | forced to True | 6.30 | 9.4 GB |
| int8 | default (False on Intel) | 2.29 | 9.7 GB |
| fp8 | default | 3.48 | 9.5 GB |

## 4. llama.cpp with the merged GGUF

Time is for both steps, without loading the model.

| Build | Quant | Seed | Tokens | tokens/s | Time | VRAM / shared, GB | Load |
|---|---|---|---|---|---|---|---|
| Vulkan | Q8_0 | 5 | 1262 | 42.1 | 31.8 s | 9.4 / 0.2 | 7.8 s |
| Vulkan | Q8_0 | 6 | 1245 | 42.2 | 30.4 s | 9.4 / 0.3 | |
| Vulkan | Q8_0 | 7 | 876 | 42.4 | 21.5 s | 9.4 / 0.3 | |
| Vulkan | Q4_K_M | 5 | 1061 | 68.4 | 16.7 s | 6.3 / 0.2 | 5.2 s |
| Vulkan | Q4_K_M | 6 | 1493 | 68.3 | 22.8 s | 6.3 / 0.3 | |
| Vulkan | Q4_K_M | 7 | 969 | 68.8 | 15.0 s | 6.3 / 0.3 | |
| SYCL | Q8_0 | 5 | 1205 | 47.6 | 33.0 s | 9.7 / 0.2 | 78.4 s |

All seven captions were valid JSON. In one Q4 caption three text elements had no `text` field, and the sign in that picture came out misspelled.

Q8_0 without the LoRA plus a separate F16 LoRA GGUF (`--lora`), Vulkan: 874 tokens at 37 tokens/s.

## 5. Drawing

Ideogram 4.6 Q6_K, 12 steps, 2048x2048, `--reserve-vram 7.5 --cache-none --disable-pinned-memory`: 116, 120, 143 and 150 s per picture, about 9.1 s per step in the one run where steps were timed.

Diffusion model formats, same caption and seed, 2048x2048, one run each:

| Model | s/step | Total | VRAM / shared, GB |
|---|---|---|---|
| Q6_K GGUF | 9.13 | 141 s | 8.1 / 0.2 |
| official `ideogram_4.6_int8_convrot.safetensors` | 9.15 | 127 s | 8.7 / 0.2 |
| the same int8 file, `supports_int8_compute` forced to True | 11.21 | 148 s | 9.6 / 0.1 |

So int8 math helps the language model but slows down drawing.

Reserving less VRAM did not help:

| Model | `--reserve-vram` | s/step | Total | VRAM / shared, GB |
|---|---|---|---|---|
| official int8 | 6 | 9.20 | 151 s | 10.2 / 6.9 |
| official int8 | 5 | 14.76 | 217 s | 10.7 / 6.4 |
| Q6_K GGUF | 6 | 8.71 | 154 s | 11.0 / 6.0 |
| Q6_K GGUF | 5 | 97.7 | stopped after 222 s | 11.5 / 0.6 |

## 6. This tool from a clean folder

| Step | Result |
|---|---|
| `setup` with the build | 106 s, the GGUF is byte-identical to the one used above |
| `caption`, 1920x1088 | 860 tokens at 42 tokens/s |
| prompt mode with drawing, 1920x1088 | 755 tokens at 42 tokens/s, 138 s in total including starting llama.cpp and ComfyUI |

Three captions per quant are not enough to judge caption quality.
