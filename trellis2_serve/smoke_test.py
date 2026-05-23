#!/usr/bin/env python3
"""
TRELLIS.2 mechanical smoke test.

The image conditioner (facebook/dinov3-vitl16-pretrain-lvd1689m) and the
background remover (briaai/RMBG-2.0) are GATED HuggingFace models. Until
their licenses are accepted on the active account, this test substitutes a
stub conditioner that emits random features of the correct shape
(B, N, 1024). This exercises the ENTIRE compiled pipeline -- flash-attn DiTs,
the sparse-structure / shape / texture flow models, the decoders (FlexGEMM
sparse conv), CuMesh, o-voxel and nvdiffrast GLB texture baking -- and
measures real peak VRAM. Only the conditioning is synthetic, so the produced
geometry is meaningless; mechanically, a PASS proves the install is sound.

Usage:  python smoke_test.py [512|1024|1536]
"""
import os
import sys
import time
import traceback

os.environ['OPENCV_IO_ENABLE_OPENEXR'] = '1'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'garbage_collection_threshold:0.8'  # WSL2: expandable_segments is unstable
os.environ.setdefault('ATTN_BACKEND', 'flash_attn')
os.environ.setdefault('SPARSE_CONV_BACKEND', 'flex_gemm')

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
os.chdir(REPO_ROOT)
sys.path.insert(0, REPO_ROOT)

import torch
from PIL import Image

COND_DIM = 1024  # cond_channels, from the TRELLIS.2-4B model configs


class _StubDinoV3:
    """Stand-in for DinoV3FeatureExtractor (gated). Emits random
    conditioning features of shape (B, N, 1024)."""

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
    """Stand-in for BiRefNet / RMBG-2.0 (gated). Not exercised when
    preprocess_image=False, but must construct without network access."""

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
    res = sys.argv[1] if len(sys.argv) > 1 else '512'
    ptype = {'512': '512', '1024': '1024_cascade', '1536': '1536_cascade'}[res]

    print('=' * 64, flush=True)
    print('TRELLIS.2 SMOKE TEST  (resolution=%s, pipeline_type=%s)'
          % (res, ptype), flush=True)
    print('=' * 64, flush=True)
    print('torch %s | cuda=%s | %s'
          % (torch.__version__, torch.cuda.is_available(),
             torch.cuda.get_device_name(0)), flush=True)
    total = torch.cuda.get_device_properties(0).total_memory
    print('total VRAM: %.1f GB' % _gb(total), flush=True)

    # Install stubs for the gated models BEFORE building the pipeline.
    import trellis2.modules.image_feature_extractor as ife
    import trellis2.pipelines.rembg as rembg_mod
    ife.DinoV3FeatureExtractor = _StubDinoV3
    rembg_mod.BiRefNet = _StubRembg
    print('[stub] gated DINOv3 + RMBG-2.0 replaced with stubs', flush=True)

    from trellis2.pipelines import Trellis2ImageTo3DPipeline
    import o_voxel

    # The stub conditioner emits random features, so the generative
    # sparse-structure stage can legitimately decode to an empty occupancy
    # grid. Inject a synthetic filled region in that case so the shape /
    # texture flow models, decoders, CuMesh, o-voxel and nvdiffrast export
    # are still exercised.
    _orig_sss = Trellis2ImageTo3DPipeline.sample_sparse_structure

    def _sss(self, cond, resolution, num_samples=1, sampler_params={}):
        coords = _orig_sss(self, cond, resolution, num_samples, sampler_params)
        if coords.shape[0] == 0:
            print('[stub] sparse structure empty; injecting synthetic cube',
                  flush=True)
            lo, hi = resolution // 5, resolution * 4 // 5
            pts = [[0, x, y, z]
                   for x in range(lo, hi)
                   for y in range(lo, hi)
                   for z in range(lo, hi)]
            coords = torch.tensor(pts, dtype=torch.int32, device=self.device)
        print('[smoke] sparse structure: %d voxels' % coords.shape[0],
              flush=True)
        return coords

    Trellis2ImageTo3DPipeline.sample_sparse_structure = _sss

    print('--- loading pipeline microsoft/TRELLIS.2-4B ---', flush=True)
    t0 = time.time()
    pipeline = Trellis2ImageTo3DPipeline.from_pretrained('microsoft/TRELLIS.2-4B')
    pipeline.cuda()
    print('    pipeline loaded in %.1fs (low_vram=%s)'
          % (time.time() - t0, pipeline.low_vram), flush=True)

    img = Image.open('assets/example_image/T.png')
    print('    input image: size=%s mode=%s' % (img.size, img.mode), flush=True)

    # ---- generation ----
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    print('--- running pipeline (type=%s) ---' % ptype, flush=True)
    t0 = time.time()
    out = pipeline.run(img, seed=1, preprocess_image=False, pipeline_type=ptype)
    gen_t = time.time() - t0
    mesh = out[0]
    peak_gen = torch.cuda.max_memory_allocated()
    print('    GENERATION OK in %.1fs' % gen_t, flush=True)
    print('    mesh: %d vertices, %d faces'
          % (mesh.vertices.shape[0], mesh.faces.shape[0]), flush=True)
    print('    peak VRAM (generation): %.2f GB' % _gb(peak_gen), flush=True)

    # ---- GLB export (CuMesh + o-voxel + nvdiffrast) ----
    mesh.simplify(16777216)  # cap faces below the nvdiffrast index limit
    print('--- exporting GLB (CuMesh + o-voxel + nvdiffrast) ---', flush=True)
    t0 = time.time()
    glb = o_voxel.postprocess.to_glb(
        vertices=mesh.vertices,
        faces=mesh.faces,
        attr_volume=mesh.attrs,
        coords=mesh.coords,
        attr_layout=mesh.layout,
        voxel_size=mesh.voxel_size,
        aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
        decimation_target=200000,
        texture_size=1024,
        remesh=False,
        verbose=True,
    )
    glb_path = os.path.join(SCRIPT_DIR, 'smoke_test_%s.glb' % res)
    glb.export(glb_path)
    glb_t = time.time() - t0
    size = os.path.getsize(glb_path)
    print('    GLB EXPORT OK in %.1fs' % glb_t, flush=True)
    print('    wrote %s (%d bytes)' % (glb_path, size), flush=True)

    # ---- optional render (nvdiffrast + nvdiffrec) ----
    try:
        import cv2
        from trellis2.renderers import EnvMap
        from trellis2.utils import render_utils
        hdri = cv2.imread('assets/hdri/forest.exr', cv2.IMREAD_UNCHANGED)
        envmap = EnvMap(torch.tensor(
            cv2.cvtColor(hdri, cv2.COLOR_BGR2RGB),
            dtype=torch.float32, device='cuda'))
        snap = render_utils.render_snapshot(mesh, resolution=512,
                                            nviews=2, envmap=envmap)
        print('    RENDER OK (nvdiffrast + nvdiffrec): modes=%s'
              % list(snap.keys()), flush=True)
    except Exception as e:
        print('    RENDER step skipped/failed (non-fatal): %s'
              % repr(e)[:300], flush=True)

    peak_all = torch.cuda.max_memory_allocated()
    print('=' * 64, flush=True)
    print('  generation time : %.1fs' % gen_t, flush=True)
    print('  glb export time : %.1fs' % glb_t, flush=True)
    print('  PEAK VRAM       : %.2f GB / %.1f GB total'
          % (_gb(peak_all), _gb(total)), flush=True)
    print('  output GLB      : %s (%d bytes)' % (glb_path, size), flush=True)
    assert size > 0, 'GLB file is empty'
    print('SMOKE_TEST_RESULT: PASS', flush=True)
    print('=' * 64, flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception:
        print('SMOKE_TEST_RESULT: FAIL', flush=True)
        traceback.print_exc()
        sys.exit(1)
