"""Merge a ComfyUI Qwen3-VL-8B text encoder and the Ideogram 4.6 magic prompt LoRA into one BF16 GGUF.

Text part only (no vision), on the CPU, one tensor at a time. Needs torch, numpy, gguf, safetensors
and, for the packed encoder formats, comfy_kitchen: ComfyUI's own Python has all of them once
"gguf" is installed.
"""
import json
import os
import time

LAYERS, HIDDEN, FFN, VOCAB = 36, 4096, 12288, 151936
NAMES = {
    'self_attn.q_proj': ('attn_q', (HIDDEN, HIDDEN)), 'self_attn.k_proj': ('attn_k', (1024, HIDDEN)),
    'self_attn.v_proj': ('attn_v', (1024, HIDDEN)), 'self_attn.o_proj': ('attn_output', (HIDDEN, HIDDEN)),
    'mlp.gate_proj': ('ffn_gate', (FFN, HIDDEN)), 'mlp.up_proj': ('ffn_up', (FFN, HIDDEN)),
    'mlp.down_proj': ('ffn_down', (HIDDEN, FFN)), 'input_layernorm': ('attn_norm', (HIDDEN,)),
    'post_attention_layernorm': ('ffn_norm', (HIDDEN,)), 'self_attn.q_norm': ('attn_q_norm', (128,)),
    'self_attn.k_norm': ('attn_k_norm', (128,)),
}


def load_weight(f, keys, name):
    """Return one encoder weight as float32, unpacking ComfyUI's quantized formats."""
    import torch
    x = f.get_tensor(name + '.weight')
    if name + '.comfy_quant' not in keys:
        return x.float()
    q = json.loads(bytes(f.get_tensor(name + '.comfy_quant').tolist()))
    part = lambda p: f.get_tensor(f'{name}.weight_{p}') if f'{name}.weight_{p}' in keys else None
    if q['format'] == 'float8_e4m3fn':
        return x.float() * part('scale').float()
    if q['format'] == 'int8_tensorwise':
        if q.get('convrot'):
            from comfy_kitchen.backends.eager.quantization import dequantize_int8_convrot_weight
            return dequantize_int8_convrot_weight(x, part('scale'), q['convrot_groupsize'])
        return x.float() * part('scale').float()
    if q['format'] == 'asym_w4a8_int8':
        import comfy_kitchen
        return comfy_kitchen.dequantize_w4a8_int8_weight(
            x, part('s_rel'), part('s_channel'), codebook=part('codebook'), correction=part('correction'),
            group_size=q['group_size'], convrot_groupsize=q['convrot_groupsize'], output_dtype=torch.float32)
    raise SystemExit(f"Text encoder format {q['format']} is not supported. Use the w4a8, int8_convrot, fp8 or bf16 file.")


def add_vocab(w, folder):
    import gguf
    vocab = json.load(open(os.path.join(folder, 'vocab.json'), encoding='utf-8'))
    added = json.load(open(os.path.join(folder, 'tokenizer_config.json'), encoding='utf-8'))['added_tokens_decoder']
    tokens = [f'[PAD{i}]' for i in range(VOCAB)]
    types = [gguf.TokenType.UNUSED] * VOCAB
    for token, i in vocab.items():
        tokens[i], types[i] = token, gguf.TokenType.NORMAL
    for i, a in added.items():
        tokens[int(i)] = a['content']
        types[int(i)] = gguf.TokenType.CONTROL if a.get('special') else gguf.TokenType.USER_DEFINED
    with open(os.path.join(folder, 'merges.txt'), encoding='utf-8') as f:
        merges = [line.rstrip('\n') for line in f if line.strip() and not line.startswith('#version')]
    w.add_tokenizer_model('gpt2'); w.add_tokenizer_pre('qwen2')
    w.add_token_list(tokens); w.add_token_types(types); w.add_token_merges(merges)
    w.add_eos_token_id(151645); w.add_pad_token_id(151643); w.add_add_bos_token(False)


def build(tokenizer, encoder, lora, out):
    try:
        import gguf
        import numpy as np
        import torch
        from safetensors import safe_open
    except ImportError as e:
        raise SystemExit(f'Missing Python package: {e.name}. Install it with:  python -m pip install {e.name}')
    t = time.time()
    f = safe_open(encoder, 'pt'); keys = set(f.keys())
    adapter = safe_open(lora, 'pt') if lora else None
    adapter_keys = set(adapter.keys()) if lora else set()
    if 'lm_head.weight' not in keys or f'model.layers.{LAYERS - 1}.mlp.up_proj.weight' not in keys:
        raise SystemExit(f'{encoder} does not look like the Qwen3-VL-8B text encoder.')

    w = gguf.GGUFWriter(out, 'qwen3')
    w.add_name('Qwen3-VL-8B Ideogram 4.6 Magic Prompt'); w.add_file_type(gguf.LlamaFileType.MOSTLY_BF16)
    w.add_block_count(LAYERS); w.add_context_length(262144); w.add_embedding_length(HIDDEN); w.add_feed_forward_length(FFN)
    w.add_head_count(32); w.add_head_count_kv(8); w.add_key_length(128); w.add_value_length(128)
    w.add_layer_norm_rms_eps(1e-6); w.add_rope_freq_base(5000000.0); w.add_vocab_size(VOCAB)
    add_vocab(w, tokenizer)

    plan = [('token_embd', 'model.embed_tokens', (VOCAB, HIDDEN)), ('output_norm', 'model.norm', (HIDDEN,)), ('output', 'lm_head', (VOCAB, HIDDEN))]
    for i in range(LAYERS):
        plan += [(f'blk.{i}.{b}', f'model.layers.{i}.{a}', shape) for a, (b, shape) in NAMES.items()]
    for name, _, s in plan:
        if len(s) == 2:
            w.add_tensor_info(name + '.weight', (s[0], s[1] * 2), np.dtype(np.uint8), s[0] * s[1] * 2, raw_dtype=gguf.GGMLQuantizationType.BF16)
        else:
            w.add_tensor_info(name + '.weight', s, np.dtype(np.float32), s[0] * 4, raw_dtype=gguf.GGMLQuantizationType.F32)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_ti_data_to_file()

    merged = 0
    for n, (name, source, shape) in enumerate(plan):
        x = load_weight(f, keys, source)
        p = 'text_encoders.transformer.' + source
        if p + '.lora_A.weight' in adapter_keys:
            a, b = adapter.get_tensor(p + '.lora_A.weight').float(), adapter.get_tensor(p + '.lora_B.weight').float()
            x = x + (adapter.get_tensor(p + '.alpha').item() / a.shape[0]) * (b @ a)
            merged += 1
        if tuple(x.shape) != shape:
            raise SystemExit(f'{source}: unexpected shape {tuple(x.shape)}, expected {shape}')
        w.write_tensor_data(x.to(torch.bfloat16).view(torch.uint8).numpy() if len(shape) == 2 else x.numpy())
        if n % 40 == 0:
            print(f'  {100 * n // len(plan)}%', flush=True)
    w.close()
    if lora and merged != LAYERS * 7:
        raise SystemExit(f'Only {merged} of {LAYERS * 7} LoRA layers matched: wrong LoRA file?')
    print(f'  done in {time.time() - t:.0f} s', flush=True)
