#!/usr/bin/env python3
"""
GLB -> FBX conversion for the TRELLIS.2 server.

Roles:
  * library -- `convert_glb_to_fbx(glb_path, embed_textures=True)` is imported
               by the server. It drives a headless Blender (standalone build)
               as a subprocess to import the GLB and export an FBX, then
               packages the result; returns the download-artifact path.
  * worker  -- when this file is run by Blender
               (`blender --background --factory-startup --python fbx_export.py
               -- <glb> <fbx> <embed|separate>`), it uses `bpy` to import the
               GLB and export the FBX.

Embed mode    -> a single self-contained `.fbx` (textures embedded in it).
Separate mode -> a `.zip` containing the `.fbx` and its texture files.

Blender's glTF importer + FBX exporter preserve UVs and the PBR base-color
texture mapping; `embed_textures` selects embedded vs. copied-alongside.
"""
import os
import sys
import shutil
import subprocess

BLENDER_BIN = os.environ.get(
    'TRELLIS2_BLENDER', os.path.expanduser('~/trellis2/blender/blender'))
# Library dirs Blender needs on LD_LIBRARY_PATH: its own bundled libs, plus the
# X/GL client libs installed (sudo-free) into the `fbx` conda env.
_BLENDER_LIB = os.path.join(os.path.dirname(os.path.abspath(BLENDER_BIN)), 'lib')
_FBX_ENV_LIB = os.environ.get(
    'TRELLIS2_FBX_ENV_LIB',
    os.path.expanduser('~/trellis2/miniconda3/envs/fbx/lib'))


# ---------------------------------------------------------------------------
# Worker -- runs inside Blender's Python (bpy available).
# ---------------------------------------------------------------------------
def _worker(glb_path, fbx_path, mode):
    import bpy
    try:
        import addon_utils
        for addon in ('io_scene_gltf2', 'io_scene_fbx'):
            try:
                addon_utils.enable(addon, default_set=True, persistent=True)
            except Exception:
                pass
    except Exception:
        pass

    out_dir = os.path.dirname(os.path.abspath(fbx_path))
    os.makedirs(out_dir, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=glb_path)
    n_mesh = sum(1 for o in bpy.data.objects if o.type == 'MESH')
    print('worker: imported GLB -> %d mesh object(s)' % n_mesh, flush=True)
    if n_mesh == 0:
        raise RuntimeError('no mesh found in the imported GLB')

    embed = (mode == 'embed')
    if not embed:
        # GLB textures import as packed images with no file on disk. Write
        # each one out as a PNG next to the .fbx and point the image at it,
        # so the exported FBX references them as external files.
        written = []
        for i, img in enumerate(list(bpy.data.images)):
            if img.name in ('Render Result', 'Viewer Node'):
                continue
            if img.size[0] == 0 or img.size[1] == 0:
                continue
            name = bpy.path.clean_name(img.name) or ('texture_%d' % i)
            dst = os.path.join(out_dir, name + '.png')
            img.file_format = 'PNG'
            try:
                img.save(filepath=dst)
            except Exception as exc:
                print('worker: could not save image %r: %r'
                      % (img.name, exc), flush=True)
                continue
            img.filepath = dst
            img.source = 'FILE'
            written.append(os.path.basename(dst))
        print('worker: wrote external textures: %s' % (written,), flush=True)

    # embed   -> textures packed into the .fbx (path_mode COPY is required);
    # separate -> texture paths stripped to bare filenames, the PNG files sit
    #             beside the .fbx and are zipped together with it.
    bpy.ops.export_scene.fbx(
        filepath=fbx_path,
        use_selection=False,
        path_mode=('COPY' if embed else 'STRIP'),
        embed_textures=embed,
        mesh_smooth_type='FACE',
        use_mesh_modifiers=True,
    )
    if not os.path.exists(fbx_path):
        raise RuntimeError('FBX file was not written')
    print('worker: FBX written, %d bytes, mode=%s'
          % (os.path.getsize(fbx_path), mode), flush=True)


# ---------------------------------------------------------------------------
# Library -- called in the server process.
# ---------------------------------------------------------------------------
def convert_glb_to_fbx(glb_path, embed_textures=True, timeout=600):
    """Convert a GLB to FBX via headless Blender.

    Returns the path of the download artifact:
      * embed_textures=True  -> a single self-contained `.fbx`
      * embed_textures=False -> a `.zip` with the `.fbx` and its textures
    Raises RuntimeError on failure.
    """
    glb_path = os.path.abspath(glb_path)
    if not os.path.exists(glb_path):
        raise FileNotFoundError(glb_path)
    if not os.path.exists(BLENDER_BIN):
        raise RuntimeError('Blender not found at %s' % BLENDER_BIN)

    base = os.path.splitext(os.path.basename(glb_path))[0]
    out_root = os.path.dirname(glb_path)
    work = os.path.join(out_root, base + '_fbx')
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work, exist_ok=True)
    fbx_path = os.path.join(work, base + '.fbx')
    mode = 'embed' if embed_textures else 'separate'

    env = os.environ.copy()
    env['LD_LIBRARY_PATH'] = ':'.join(
        p for p in (_BLENDER_LIB, _FBX_ENV_LIB) if os.path.isdir(p))
    cmd = [BLENDER_BIN, '--background', '--factory-startup',
           '--python', os.path.abspath(__file__),
           '--', glb_path, fbx_path, mode]
    proc = subprocess.run(cmd, capture_output=True, text=True,
                          timeout=timeout, env=env)
    if proc.returncode != 0 or not os.path.exists(fbx_path):
        raise RuntimeError(
            'GLB->FBX conversion failed (rc=%s)\n--- stdout ---\n%s\n'
            '--- stderr ---\n%s'
            % (proc.returncode, proc.stdout[-1500:], proc.stderr[-1500:]))

    if embed_textures:
        final = os.path.join(out_root, base + '.fbx')
        shutil.copy2(fbx_path, final)
        shutil.rmtree(work, ignore_errors=True)
        return final

    # separate-textures mode: work/ holds the .fbx plus copied texture files
    return shutil.make_archive(
        os.path.join(out_root, base + '_fbx'), 'zip', work)


if __name__ == '__main__':
    if '--' in sys.argv:
        # invoked by Blender: ... --python fbx_export.py -- <glb> <fbx> <mode>
        _a = sys.argv[sys.argv.index('--') + 1:]
        try:
            _worker(_a[0], _a[1], _a[2])
        except Exception:
            import traceback
            traceback.print_exc()
            sys.exit(1)
    else:
        if len(sys.argv) < 2:
            print('usage: fbx_export.py <glb-file> [embed|separate]')
            sys.exit(2)
        _embed = not (len(sys.argv) > 2 and sys.argv[2] == 'separate')
        print('OUTPUT:', convert_glb_to_fbx(sys.argv[1], embed_textures=_embed))
