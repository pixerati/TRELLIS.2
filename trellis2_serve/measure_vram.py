#!/usr/bin/env python3
"""
TRELLIS.2 VRAM measurement.

Loads the pipeline once and runs an image-to-3D generation at 512, 1024 and
1536 resolution, recording peak GPU memory for each. Uses the same stub
conditioner as smoke_test.py (the real DINOv3 / RMBG-2.0 models are gated).
To make the numbers conservative, the stubbed sparse-structure stage injects
a DENSE synthetic occupancy region so the high-resolution token cap is hit --
close to the worst case for any real object.

Output: a line `VRAM_TABLE_JSON: [...]` with per-resolution peak VRAM.
"""
import os
import sys
import time
import json
import traceback

os.environ['OPENCV_IO_ENABLE_OPENEXR'] = '1'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
os.environ.setdefault('ATTN_BACKEND', 'flash_attn')
os.environ.setdefault('SPARSE_CONV_BACKEND', 'flex_gemm')

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
os.chdir(REPO_ROOT)
sys.path.insert(0, REPO_ROOT)

import torch
from PIL import Image

COND_DIM = 1024


class _StubDinoV3:
    def __init__(self, model_name=None, image_size=512, **kw):
        self.model_name = model_name
        self.image_size = image_size

    def to(self, device):
        return self

    def cuda(self):
        return self

    def cpu(self):
        return self

    @torch.no_grad()
    def __call__(self, image):
        if isinstance(image, list):
            b = len(image)
        elif isinstance(image, torch.Tensor):
            b = image.shape[0]
        else:
            b = 1
        n = (int(self.image_size) // 16) ** 2 + 5
        gen = torch.Generator(device='cuda').manual_seed(20260520)
        return torch.randn(b, n, COND_DIM, generator=gen,
                           device='cuda', dtype=torch.float32)


class _StubRembg:
    def __init__(self, *a, **k):
        pass

    def to(self, device):
        return self

    def cuda(self):
        return self

    def cpu(self):
        return self

    def __call__(self, image):
        return image


def _gb(x):
    return x / (1024 ** 3)


def main():
    import trellis2.modules.image_feature_extractor as ife
    import trellis2.pipelines.rembg as rembg_mod
    ife.DinoV3FeatureExtractor = _StubDinoV3
    rembg_mod.BiRefNet = _StubRembg

    from trellis2.pipelines import Trellis2ImageTo3DPipeline

    # Inject a DENSE synthetic sparse structure so the high-res token cap is
    # reached -- a conservative (near worst-case) memory profile.
    _orig = Trellis2ImageTo3DPipeline.sample_sparse_structure

    def _sss(self, cond, resolution, num_samples=1, sampler_params={}):
        _orig(self, cond, resolution, num_samples, sampler_params)
        lo, hi = 2, int(resolution) - 2
        pts = [[0, x, y, z]
               for x in range(lo, hi)
               for y in range(lo, hi)
               for z in range(lo, hi)]
        coords = torch.tensor(pts, dtype=torch.int32, device=self.device)
        print('[measure] synthetic sparse structure: %d voxels'
              % coords.shape[0], flush=True)
        return coords

    Trellis2ImageTo3DPipeline.sample_sparse_structure = _sss

    total = torch.cuda.get_device_properties(0).total_memory
    print('GPU: %s | total VRAM %.1f GB'
          % (torch.cuda.get_device_name(0), _gb(total)), flush=True)
    print('--- loading pipeline microsoft/TRELLIS.2-4B ---', flush=True)
    t0 = time.time()
    pipeline = Trellis2ImageTo3DPipeline.from_pretrained('microsoft/TRELLIS.2-4B')
    pipeline.cuda()
    print('    loaded in %.1fs (low_vram=%s)'
          % (time.time() - t0, pipeline.low_vram), flush=True)

    img = Image.open('assets/example_image/T.png')
    results = []
    for res in ['512', '1024', '1536']:
        ptype = {'512': '512', '1024': '1024_cascade',
                 '1536': '1536_cascade'}[res]
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        rec = {'resolution': res, 'pipeline_type': ptype}
        try:
            t0 = time.time()
            out = pipeline.run(img, seed=1, preprocess_image=False,
                               pipeline_type=ptype)
            dt = time.time() - t0
            peak = torch.cuda.max_memory_allocated()
            reserved = torch.cuda.max_memory_reserved()
            mesh = out[0]
            rec.update(ok=True, seconds=round(dt, 1),
                       peak_alloc_gb=round(_gb(peak), 2),
                       peak_reserved_gb=round(_gb(reserved), 2),
                       vertices=int(mesh.vertices.shape[0]),
                       faces=int(mesh.faces.shape[0]))
            print('[%s] OK  %.1fs  peak_alloc=%.2f GB  peak_reserved=%.2f GB'
                  % (res, dt, _gb(peak), _gb(reserved)), flush=True)
            del out, mesh
        except Exception as e:
            peak = torch.cuda.max_memory_allocated()
            rec.update(ok=False, error=repr(e)[:400],
                       peak_alloc_gb=round(_gb(peak), 2))
            print('[%s] FAIL  peak_alloc=%.2f GB  %s'
                  % (res, _gb(peak), repr(e)[:300]), flush=True)
            traceback.print_exc()
        results.append(rec)
        torch.cuda.empty_cache()

    print('=' * 60, flush=True)
    print('VRAM_TABLE_JSON: ' + json.dumps(results), flush=True)
    print('=' * 60, flush=True)
    for r in results:
        if r.get('ok'):
            print('  %-5s %-14s peak %.2f GB  (%.1fs)'
                  % (r['resolution'], r['pipeline_type'],
                     r['peak_alloc_gb'], r['seconds']), flush=True)
        else:
            print('  %-5s %-14s FAILED (peak %.2f GB)'
                  % (r['resolution'], r['pipeline_type'],
                     r.get('peak_alloc_gb', 0)), flush=True)
    print('MEASURE_VRAM_DONE', flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception:
        print('MEASURE_VRAM_RESULT: FAIL', flush=True)
        traceback.print_exc()
        sys.exit(1)
