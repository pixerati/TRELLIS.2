#!/usr/bin/env python3
"""
One-shot, idempotent patch of the repository's app.py for the TRELLIS.2 server:

  1. WSL2-safe CUDA allocator (expandable_segments is unstable under WSL2).
  2. An optional in-UI notice banner (TRELLIS2_SERVER_NOTICE env var).
  3. Robust session cleanup (shutil.rmtree with ignore_errors).
  4. FBX export option -- a "Download format" radio + "Embed textures" checkbox,
     and extract_glb extended to convert the GLB to FBX.
  5. A decode cache so a repeat extract (switching GLB<->FBX, or re-clicking)
     with the same generation + decimation/texture settings reuses the GLB
     instead of re-running the costly latent->mesh->GLB decode.
  6. A GPU panel: a live GPU/VRAM stats readout and a "Free VRAM" button that
     stops the server (exit 42) so run_server.sh can release all GPU memory.
  7. Higher extract-quality defaults (decimation target and texture size).

Safe to run repeatedly.
"""
import os

APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   'app.py')

with open(APP, encoding='utf-8') as f:
    src = f.read()
orig = src

# 1. WSL2-safe allocator
src = src.replace(
    'os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"',
    'os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", '
    '"garbage_collection_threshold:0.8")  # WSL2-safe (patched by trellis2_serve)')

# 2. server-notice banner, inserted after the title markdown
if 'TRELLIS2_SERVER_NOTICE' not in src:
    banner = (
        "    _notice = os.environ.get('TRELLIS2_SERVER_NOTICE', '')\n"
        "    if _notice:\n"
        "        gr.Markdown(_notice)\n"
        "\n"
    )
    src = src.replace('    with gr.Row():', banner + '    with gr.Row():', 1)

# 3. make session cleanup robust -- end_session() calls shutil.rmtree on a
#    temp dir that may never have been created (e.g. API clients that do not
#    fire the load event), which raises a FileNotFoundError traceback.
if 'shutil.rmtree(user_dir, ignore_errors' not in src:
    src = src.replace('shutil.rmtree(user_dir)',
                      'shutil.rmtree(user_dir, ignore_errors=True)')

# 4. FBX export option -- a "Download format" radio + an "Embed textures"
#    checkbox in the extract step, and extract_glb extended to convert the
#    GLB to FBX via trellis2_serve/fbx_export.py.
_btn_old = '                    extract_btn = gr.Button("Extract GLB")'
_btn_new = (
    '                    export_format = gr.Radio(["GLB", "FBX"], value="GLB", label="Download format")\n'
    '                    fbx_embed = gr.Checkbox(value=True, label="Embed textures in FBX (off: textures in a separate folder)")\n'
    '                    extract_btn = gr.Button("Extract")'
)
if 'export_format = gr.Radio' not in src and _btn_old in src:
    src = src.replace(_btn_old, _btn_new)
    src = src.replace('gr.DownloadButton(label="Download GLB")',
                      'gr.DownloadButton(label="Download")')

_sig_old = ('    state: dict,\n'
            '    decimation_target: int,\n'
            '    texture_size: int,\n'
            '    req: gr.Request,')
_sig_new = ('    state: dict,\n'
            '    decimation_target: int,\n'
            '    texture_size: int,\n'
            '    export_format: str,\n'
            '    fbx_embed: bool,\n'
            '    req: gr.Request,')
if 'export_format: str' not in src and _sig_old in src:
    src = src.replace(_sig_old, _sig_new)

_ret_new = (
    '    download_path = glb_path\n'
    '    if str(export_format).upper() == "FBX":\n'
    '        try:\n'
    '            from fbx_export import convert_glb_to_fbx\n'
    '            download_path = convert_glb_to_fbx(glb_path, embed_textures=bool(fbx_embed))\n'
    '        except Exception as _e:\n'
    '            print("[fbx] conversion failed, serving GLB instead: %r" % _e, flush=True)\n'
    '            download_path = glb_path\n'
    '    return glb_path, download_path'
)
src = src.replace('    return glb_path, glb_path', _ret_new)

src = src.replace(
    'inputs=[output_buf, decimation_target, texture_size],',
    'inputs=[output_buf, decimation_target, texture_size, export_format, fbx_embed],')

# 5. decode cache -- factor the latent->mesh->GLB decode into a cached helper
#    so a repeat extract with the same generation + decimation/texture settings
#    (notably: switching the GLB/FBX radio) skips the costly decode.
if '_decode_to_glb' not in src:
    _decode_block = (
        '    shape_slat, tex_slat, res = unpack_state(state)\n'
        '    mesh = pipeline.decode_latent(shape_slat, tex_slat, res)[0]\n'
        '    glb = o_voxel.postprocess.to_glb(\n'
        '        vertices=mesh.vertices,\n'
        '        faces=mesh.faces,\n'
        '        attr_volume=mesh.attrs,\n'
        '        coords=mesh.coords,\n'
        '        attr_layout=pipeline.pbr_attr_layout,\n'
        '        grid_size=res,\n'
        '        aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],\n'
        '        decimation_target=decimation_target,\n'
        '        texture_size=texture_size,\n'
        '        remesh=True,\n'
        '        remesh_band=1,\n'
        '        remesh_project=0,\n'
        '        use_tqdm=True,\n'
        '    )\n'
        '    now = datetime.now()\n'
        '    timestamp = now.strftime("%Y-%m-%dT%H%M%S") + f".{now.microsecond // 1000:03d}"\n'
        '    os.makedirs(user_dir, exist_ok=True)\n'
        "    glb_path = os.path.join(user_dir, f'sample_{timestamp}.glb')\n"
        '    glb.export(glb_path, extension_webp=True)\n'
        '    torch.cuda.empty_cache()'
    )
    _helper = (
        '# Single-entry cache of the most recent latent->mesh->GLB decode, so a repeat\n'
        '# extract (e.g. switching GLB<->FBX, or re-clicking Extract) with the same\n'
        '# generation and the same decimation/texture settings skips the costly decode.\n'
        "_extract_glb_cache = {'key': None, 'glb': None}\n"
        '\n'
        '\n'
        'def _decode_to_glb(state, decimation_target, texture_size, user_dir):\n'
        '    """Decode latents into a GLB; reuse a cached GLB on an identical request."""\n'
        "    sf, co = state['shape_slat_feats'], state['coords']\n"
        "    key = ((sf.shape, co.shape, int(state['res']),\n"
        '            float(sf.sum()), float(co.sum())),\n'
        '           int(decimation_target), int(texture_size))\n'
        "    prev = _extract_glb_cache.get('glb')\n"
        "    if _extract_glb_cache.get('key') == key and prev and os.path.exists(prev):\n"
        "        print('[extract] reusing cached GLB (same generation + settings)',\n"
        '              flush=True)\n'
        '        return prev\n'
    ) + _decode_block + (
        '\n'
        "    _extract_glb_cache['key'] = key\n"
        "    _extract_glb_cache['glb'] = glb_path\n"
        '    return glb_path\n'
        '\n'
        '\n'
    )
    if _decode_block in src:
        src = src.replace(
            _decode_block,
            '    glb_path = _decode_to_glb(state, decimation_target, '
            'texture_size, user_dir)')
        src = src.replace('def extract_glb(', _helper + 'def extract_glb(', 1)

# 6. GPU panel -- a live GPU/VRAM stats readout (refreshed by a gr.Timer) plus
#    a "Free VRAM" button that stops the server (exit 42) so the run_server.sh
#    supervisor can release all GPU memory and serve the parked reload page.
if 'free_vram_btn' not in src:
    _gpu_func = (
        'def _free_vram():\n'
        '    """Stop the server (exit 42) so run_server.sh frees all GPU VRAM."""\n'
        '    import threading\n'
        '    threading.Timer(1.5, lambda: os._exit(42)).start()\n'
        '    return ("Freeing VRAM: the server is stopping to release all GPU "\n'
        '            "memory. Refresh this page (F5) in a few seconds for the "\n'
        '            "reload page.")\n'
        '\n'
        '\n'
        'def _gpu_stats():\n'
        '    """Live GPU utilization + VRAM (whole-card totals, via nvidia-smi)."""\n'
        '    import subprocess\n'
        '    try:\n'
        '        out = subprocess.run(\n'
        "            ['nvidia-smi',\n"
        "             '--query-gpu=utilization.gpu,memory.used,memory.total',\n"
        "             '--format=csv,noheader,nounits'],\n"
        '            capture_output=True, text=True, timeout=4).stdout.strip()\n'
        "        util, used, total = [p.strip() for p in out.split(',')[:3]]\n"
        '        used_gb, total_gb = float(used) / 1024.0, float(total) / 1024.0\n'
        '        return ("**GPU** %s%%  &nbsp;|&nbsp;  **VRAM** %.1f / %.1f GB  "\n'
        '                "(%.1f GB free)" % (util, used_gb, total_gb,\n'
        '                                    total_gb - used_gb))\n'
        '    except Exception as exc:\n'
        '        return "GPU stats unavailable (%s)" % type(exc).__name__\n'
        '\n'
        '\n'
    )
    src = src.replace(
        'with gr.Blocks(delete_cache=(600, 600)) as demo:',
        _gpu_func + 'with gr.Blocks(delete_cache=(600, 600)) as demo:', 1)
    _gpu_ui = (
        '            with gr.Accordion(label="GPU", open=True):\n'
        '                gpu_stats = gr.Markdown("GPU stats loading...")\n'
        '                gpu_timer = gr.Timer(3.0)\n'
        '                gr.Markdown("Free **all** GPU VRAM for another "\n'
        '                            "application -- the server stops and this "\n'
        '                            "page becomes a reload page.")\n'
        '                free_vram_btn = gr.Button("Free VRAM (stop server)", variant="stop")\n'
        '                _vram_status = gr.Markdown("")\n'
        '\n'
    )
    src = src.replace(
        '            image_prompt = gr.Image(label="Image Prompt"',
        _gpu_ui + '            image_prompt = gr.Image(label="Image Prompt"', 1)
    src = src.replace(
        '    demo.load(start_session)',
        '    demo.load(start_session)\n'
        '    demo.load(_gpu_stats, outputs=[gpu_stats])', 1)
    src = src.replace(
        '    demo.unload(end_session)',
        '    demo.unload(end_session)\n'
        '\n'
        '    free_vram_btn.click(_free_vram, outputs=[_vram_status], '
        'api_name="free_vram")\n'
        '    gpu_timer.tick(_gpu_stats, outputs=[gpu_stats], queue=False, '
        'show_progress="hidden", api_name="gpu_stats")', 1)

# 7. Raise the extract-quality ceiling -- the decimation/texture-size defaults
#    were conservative; default them high and widen the decimation range so the
#    extracted GLB/FBX keeps more of the generated detail.
src = src.replace(
    'decimation_target = gr.Slider(100000, 1000000, label="Decimation Target", value=500000, step=10000)',
    'decimation_target = gr.Slider(100000, 3000000, label="Decimation Target (higher = more detail)", value=1000000, step=100000)')
src = src.replace(
    'texture_size = gr.Slider(1024, 4096, label="Texture Size", value=2048, step=1024)',
    'texture_size = gr.Slider(1024, 4096, label="Texture Size", value=4096, step=1024)')

if src != orig:
    with open(APP, 'w', encoding='utf-8') as f:
        f.write(src)
    print('patch_app: app.py patched')
else:
    print('patch_app: app.py already patched (no change)')
