"""Fast Ideogram 4.6 Magic Prompt: llama.cpp writes the caption, ComfyUI draws the picture.

    python magic.py setup --comfy <ComfyUI folder> --llama <llama.cpp folder>
    python magic.py draw "your prompt"
    python magic.py caption "..."      only print the caption
    python magic.py                    ask for prompts one after another
"""
import argparse
import ast
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
HOME = os.environ.get('MAGIC_PROMPT_HOME') or HERE  # where the config, the language model and the logs live
CONFIG = os.path.join(HOME, 'config.json')
COMFY, LLAMA = 'http://127.0.0.1:8188', 'http://127.0.0.1:8123'
EXE = '.exe' if os.name == 'nt' else ''
HF = 'https://huggingface.co/'
IDEO = HF + 'ideogram-ai/Ideogram-4.6-dev-Comfy'
MODEL_EXT = ('.safetensors', '.gguf')


class Problem(Exception):
    pass


# ---------------------------------------------------------------- helpers

def call(url, data=None, timeout=30):
    body = None if data is None else json.dumps(data).encode()
    req = urllib.request.Request(url, body, {'Content-Type': 'application/json'})
    raw = urllib.request.urlopen(req, timeout=timeout).read()
    return json.loads(raw) if raw else None


def alive(url):
    try:
        urllib.request.urlopen(url, timeout=2)
        return True
    except Exception:
        return False


def start(cmd, cwd, url, name, limit=180):
    log = os.path.join(HOME, name + '.log')
    proc = subprocess.Popen(cmd, cwd=cwd, stdout=open(log, 'w', encoding='utf-8'), stderr=subprocess.STDOUT)
    t = time.time()
    while not alive(url):
        if proc.poll() is not None or time.time() - t > limit:
            stop(proc)
            raise Problem(f'{name} did not start. The reason is at the end of {log}')
        time.sleep(.5)
    return proc


def stop(proc):
    if proc and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(15)
        except subprocess.TimeoutExpired:
            proc.kill()


def find(models, folders, *words):
    """Files under models/<folder> whose name contains all the words."""
    found = []
    for folder in folders:
        for root, _, files in os.walk(os.path.join(models, folder)):
            found += [os.path.join(root, f) for f in files if f.endswith(MODEL_EXT) and all(x in f.lower() for x in words)]
    return sorted(found)


def model_name(path):
    """The name ComfyUI uses: the path below models/<folder>."""
    parts = os.path.normpath(path).split(os.sep)
    for folder in ('diffusion_models', 'unet', 'text_encoders', 'clip', 'vae'):
        if folder in parts[:-1]:
            return os.sep.join(parts[parts.index(folder) + 1:])
    return parts[-1]


def config():
    if not os.path.exists(CONFIG):
        raise Problem('Run setup first:  python magic.py setup --comfy <ComfyUI folder> --llama <llama.cpp folder>')
    return json.load(open(CONFIG, encoding='utf-8'))


# ---------------------------------------------------------------- setup

def setup(a):
    root = os.path.abspath(a.comfy)
    app = root if os.path.exists(os.path.join(root, 'main.py')) else os.path.join(root, 'ComfyUI')
    llama = os.path.abspath(a.llama)
    models = os.path.abspath(a.models) if a.models else os.path.join(app, 'models')
    missing = []

    def need(ok, text):
        print(('[ok]      ' if ok else '[missing] ') + text.split('\n')[0])
        if not ok:
            missing.append(text)

    node = os.path.join(app, 'comfy_extras', 'nodes_ideogram4.py')
    has_app = os.path.exists(os.path.join(app, 'main.py'))
    need(has_app, f'ComfyUI in {root}')
    need(os.path.exists(node) and 'MAGIC_PROMPT_T2I_CAPTION' in open(node, encoding='utf-8').read(),
         'ComfyUI with Ideogram 4.6 support\n    Update ComfyUI (tested with 0.50.0).')
    server = os.path.join(llama, 'llama-server' + EXE)
    quantize = os.path.join(llama, 'llama-quantize' + EXE)
    need(os.path.exists(server), 'llama.cpp server\n    Get llama-*-bin-win-vulkan-x64.zip from https://github.com/ggml-org/llama.cpp/releases,'
                                 '\n    unpack it and pass that folder as --llama.')

    unets = [os.path.abspath(a.unet)] if a.unet else find(models, ('diffusion_models', 'unet'), 'ideogram', '4.6')
    unet = unets[0] if unets and os.path.exists(unets[0]) else ''
    need(bool(unet), f'Ideogram 4.6 diffusion model\n    {IDEO} -> models/diffusion_models')
    if unet.endswith('.gguf'):
        nodes = os.path.join(app, 'custom_nodes')
        loaders = [os.path.join(nodes, d, 'loader.py') for d in (os.listdir(nodes) if os.path.isdir(nodes) else []) if 'gguf' in d.lower()]
        need(any(os.path.exists(p) and 'ideogram' in open(p, encoding='utf-8').read() for p in loaders),
             'ComfyUI-GGUF node that knows Ideogram\n    See "GGUF diffusion models" in the README, or use the .safetensors model.')
    clips = [os.path.abspath(a.encoder)] if a.encoder else (find(models, ('text_encoders', 'clip'), 'qwen3vl_8b', 'w4a8') or find(models, ('text_encoders', 'clip'), 'qwen3vl_8b'))
    clip = clips[0] if clips and os.path.exists(clips[0]) else ''
    need(bool(clip), f'Qwen3-VL-8B text encoder\n    {HF}Comfy-Org/Qwen3-VL (qwen3vl_8b_w4a8.safetensors) -> models/text_encoders')
    vaes = find(models, ('vae',), 'flux2', 'vae')
    need(bool(vaes), f'flux2-vae.safetensors\n    {IDEO} -> models/vae')

    gguf = os.path.abspath(a.gguf) if a.gguf else os.path.join(HOME, 'magic-prompt-8b-Q8_0.gguf')
    lora_gguf = os.path.abspath(a.lora) if a.lora else ''
    building = not a.gguf and not os.path.exists(gguf)
    loras = []
    if a.gguf:
        need(os.path.exists(gguf), 'language model ' + gguf)
    if lora_gguf:
        need(os.path.exists(lora_gguf), 'magic prompt LoRA ' + lora_gguf)
    if building:
        loras = find(models, ('loras',), 'ideogram', 'magic_prompt')
        need(bool(loras), f'Magic Prompt LoRA\n    {IDEO} (loras/) -> models/loras')
        need(os.path.exists(quantize), 'llama-quantize (comes with llama.cpp)')
        free = shutil.disk_usage(HOME).free / 2 ** 30
        need(free > 25, f'25 GB of free disk space for the build, {free:.0f} GB free now\n    Only 8 GB stay used afterwards.')
    if missing:
        raise Problem('Fix this and run setup again:\n\n' + '\n'.join('  - ' + m for m in missing))
    if a.check:
        print('\nEverything is in place.')
        return

    if building:
        sys.path.insert(0, HERE)  # ComfyUI's embedded Python does not add the script folder itself
        from build_gguf import build
        tmp, part = os.path.join(HOME, 'tmp-bf16.gguf'), gguf + '.part'
        try:
            print('\nMerging the LoRA into the language model, about two minutes...', flush=True)
            build(os.path.join(app, 'comfy', 'text_encoders', 'qwen25_tokenizer'), clip, loras[0], tmp)
            print('Compressing to Q8...', flush=True)
            r = subprocess.run([quantize, tmp, part, 'Q8_0'], capture_output=True, text=True, errors='replace')
            if r.returncode:
                raise Problem('llama-quantize failed:\n' + (r.stdout + r.stderr)[-1500:])
            os.replace(part, gguf)
        finally:
            for f in (tmp, part):
                if os.path.exists(f):
                    os.remove(f)

    json.dump(dict(app=app, root=root, server=server, device=a.device, gguf=gguf, lora=lora_gguf, unet=model_name(unet),
                   clip=model_name(clip), vae=model_name(vaes[0]), comfy_args=a.comfy_args),
              open(CONFIG, 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
    print('\nReady. Try:  python magic.py draw "your prompt"')


# ---------------------------------------------------------------- caption

def constants(app):
    """The system prompts live in ComfyUI's own node file. Read them without importing ComfyUI."""
    src = open(os.path.join(app, 'comfy_extras', 'nodes_ideogram4.py'), encoding='utf-8').read()
    want = {'MAGIC_PROMPT_T2I_BRIEF', 'MAGIC_PROMPT_T2I_CAPTION', 'ELEMENT_KEYS'}
    found = {n.targets[0].id: ast.literal_eval(n.value) for n in ast.parse(src).body
             if isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', '') in want}
    if set(found) != want:
        raise Problem('This ComfyUI version stores the magic prompts differently. Tested with 0.50.0.')
    return found


def first_json(text):
    i = text.find('{')
    while i >= 0:
        try:
            return json.JSONDecoder(strict=False).raw_decode(text[i:])[0]
        except ValueError:
            i = text.find('{', i + 1)
    return None


def write_caption(c, idea, w, h, seed):
    k = constants(c['app'])
    w0, h0 = min(w, 6 * h), min(h, 6 * w)
    d = math.gcd(w0, h0)
    ratio = f'{w0 // d}:{h0 // d}'
    if alive(COMFY + '/system_stats'):  # the language model needs about 9 GB of VRAM
        call(COMFY + '/free', {'unload_models': True, 'free_memory': True})
    cmd = [c['server'], '-m', c['gguf'], '-ngl', '99', '-c', '8192', '-np', '1', '--host', '127.0.0.1', '--port', '8123']
    if c['lora']:
        cmd += ['--lora', c['lora']]
    if c['device']:
        cmd += ['--device', c['device']]
    n = ms = 0

    def ask(system, text):
        nonlocal n, ms
        for attempt in range(3):
            r = call(LLAMA + '/completion', dict(
                prompt=f'<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n',
                n_predict=3072, temperature=.7, top_k=20, top_p=.8, min_p=0, repeat_penalty=1.0, seed=seed + attempt, cache_prompt=False), 900)
            n += r['timings']['predicted_n']
            ms += r['timings']['predicted_ms']
            data = first_json(r['content'])
            if data:
                return data
        raise Problem('The language model returned broken JSON three times. Try another prompt.')

    if alive(LLAMA + '/health'):
        raise Problem('Port 8123 is already in use.')
    server = start(cmd, os.path.dirname(c['server']), LLAMA + '/health', 'llama')
    try:
        brief = ask(k['MAGIC_PROMPT_T2I_BRIEF'], f'Aspect ratio: {ratio}\nPrompt: {idea}').get('prompt', idea)
        cap = ask(k['MAGIC_PROMPT_T2I_CAPTION'], f'Aspect ratio: {ratio}\nPrompt: {brief}')
    finally:
        stop(server)
    # same clean-up as ComfyUI's Ideogram46MagicPrompt node
    cap.pop('aspect_ratio', None)
    comp = cap.get('compositional_deconstruction', {})
    if 'elements' in comp:
        comp['elements'] = [{x: e[x] for x in [*k['ELEMENT_KEYS'], *e] if x in e and x != 'bbox'} for e in comp['elements']]
    print(f'  {n} tokens, {n / (ms / 1000):.0f} tokens/s', file=sys.stderr, flush=True)
    return json.dumps(cap, ensure_ascii=False, separators=(',', ':'))


# ---------------------------------------------------------------- picture

def graph(c, text, w, h, seed):
    def n(kind, **inputs):
        return {'class_type': kind, 'inputs': inputs}
    unet = n('UnetLoaderGGUF', unet_name=c['unet']) if c['unet'].endswith('.gguf') else n('UNETLoader', unet_name=c['unet'], weight_dtype='default')
    return {
        '1': unet,
        '2': n('CLIPLoader', clip_name=c['clip'], type='ideogram4', device='default'),
        '3': n('VAELoader', vae_name=c['vae']),
        '4': n('CLIPTextEncode', clip=['2', 0], text=text),
        '5': n('KSamplerSelect', sampler_name='euler'),
        '6': n('RandomNoise', noise_seed=seed),
        '7': n('BasicGuider', model=['1', 0], conditioning=['4', 0]),
        '8': n('Ideogram4Scheduler', steps=12, width=w, height=h, mu=1.25, std=2.25, alpha=.25),
        '9': n('EmptyFlux2LatentImage', width=w, height=h, batch_size=1),
        '10': n('SamplerCustomAdvanced', noise=['6', 0], guider=['7', 0], sampler=['5', 0], sigmas=['8', 0], latent_image=['9', 0]),
        '11': n('VAEDecode', samples=['10', 0], vae=['3', 0]),
        '12': n('SaveImage', images=['11', 0], filename_prefix='ideogram_magic'),
    }


comfy = None  # the ComfyUI we started ourselves, if any


def draw_picture(c, text, w, h, seed):
    global comfy
    if not alive(COMFY + '/system_stats'):
        portable = os.path.join(c['root'], 'python_embeded', 'python.exe')
        cmd = [portable if os.path.exists(portable) else sys.executable, '-s', os.path.join(c['app'], 'main.py'),
               '--listen', '127.0.0.1', '--port', '8188', '--disable-auto-launch', *c['comfy_args']]
        comfy = start(cmd, c['root'], COMFY + '/system_stats', 'comfyui')
    try:
        job = call(COMFY + '/prompt', {'prompt': graph(c, text, w, h, seed)})['prompt_id']
    except urllib.error.HTTPError as e:
        raise Problem('ComfyUI refused the workflow:\n' + e.read().decode(errors='replace')[:1500])
    while job not in (history := call(COMFY + '/history/' + job)):
        if comfy and comfy.poll() is not None:
            raise Problem('ComfyUI stopped while drawing. See ' + os.path.join(HOME, 'comfyui.log'))
        time.sleep(1)
    result = history[job]
    if result['status']['status_str'] != 'success':
        raise Problem('ComfyUI: ' + '; '.join(str(m[1].get('exception_message')) for m in result['status']['messages'] if m[0] == 'execution_error'))
    return result['outputs']['12']['images'][0]


def run(c, idea, size, seed):
    try:
        w, h = (int(x) for x in size.lower().split('x'))
    except ValueError:
        raise Problem('Size must look like 1920x1088')
    if w % 16 or h % 16 or min(w, h) < 256:
        raise Problem('Width and height must be divisible by 16 and at least 256')
    seed = random.randrange(2 ** 31) if seed is None else seed
    t = time.time()
    if alive(COMFY + '/system_stats'):
        q = call(COMFY + '/queue')
        if q['queue_running'] or q['queue_pending']:
            raise Problem('ComfyUI is busy with another picture, wait for it to finish.')
    print('1/2 writing the caption...', file=sys.stderr, flush=True)
    text = write_caption(c, idea, w, h, seed)
    print('2/2 drawing...', file=sys.stderr, flush=True)
    im = draw_picture(c, text, w, h, seed)
    print(f"Done in {time.time() - t:.0f} s: {os.path.join(im['subfolder'], im['filename'])} in ComfyUI's output folder, seed {seed}", flush=True)


# ---------------------------------------------------------------- command line

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', metavar='setup | draw | caption')
    s = sub.add_parser('setup', help='check the files, build the language model, save the paths')
    s.add_argument('--comfy', required=True, help='ComfyUI folder (the portable one or a git clone)')
    s.add_argument('--llama', required=True, help='folder with llama-server')
    s.add_argument('--models', help="models folder, if it is not ComfyUI's own")
    s.add_argument('--unet', help='diffusion model file, if several are installed')
    s.add_argument('--encoder', help='Qwen3-VL-8B text encoder file, if several are installed')
    s.add_argument('--gguf', help='use this language model instead of building one')
    s.add_argument('--lora', help='LoRA in GGUF format to load on top of --gguf')
    s.add_argument('--device', default='', help='llama.cpp device, for example Vulkan0 (see llama-server --list-devices)')
    s.add_argument('--check', action='store_true', help='only check the files')
    s.add_argument('--comfy-args', nargs=argparse.REMAINDER, default=[], help='everything after this goes to ComfyUI')
    for name in ('draw', 'caption'):
        d = sub.add_parser(name, help='draw a picture' if name == 'draw' else 'only print the caption, to paste into ComfyUI')
        d.add_argument('prompt')
        d.add_argument('--size', default='2048x2048', help='WIDTHxHEIGHT, default 2048x2048')
        d.add_argument('--seed', type=int)
    a = p.parse_args()
    if a.cmd == 'setup':
        return setup(a)
    c = config()
    if a.cmd == 'draw':
        return run(c, a.prompt, a.size, a.seed)
    if a.cmd == 'caption':
        w, h = (int(x) for x in a.size.lower().split('x'))
        print(write_caption(c, a.prompt, w, h, random.randrange(2 ** 31) if a.seed is None else a.seed))
        return
    print('Type a prompt and press Enter. An empty line quits.')
    while idea := input('\nPrompt: ').strip():
        size = input('Size [2048x2048]: ').strip() or '2048x2048'
        try:
            run(c, idea, size, None)
        except Problem as e:
            print('\n' + str(e))


if __name__ == '__main__':
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding='utf-8', errors='replace')
    try:
        main()
    except Problem as e:
        sys.exit('\n' + str(e))
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        stop(comfy)
