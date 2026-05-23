#!/usr/bin/env python3
"""
TRELLIS.2 Gradio server -- reachable from the Windows host.

This launcher drives the repository's `app.py` UI without forking it:
  * binds the server to 0.0.0.0 so the Windows host browser can reach it
    (WSL2 forwards localhost to the distro);
  * builds the pipeline and wires the globals app.py would set in __main__;
  * integrates the VRAM budget governor by wrapping `pipeline.run`;
  * if the gated DINOv3 conditioner / RMBG-2.0 are not licensed on this HF
    account, starts in STUB mode (placeholder geometry) so the server still
    runs and is reachable -- accept the licenses and restart for real output.

Launch via:  trellis2_serve/run_server.sh
"""
import os
import sys

# WSL2-safe CUDA allocator -- overrides app.py's expandable_segments default,
# which is unstable under WSL2's GPU paravirtualization.
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'garbage_collection_threshold:0.8'
os.environ['OPENCV_IO_ENABLE_OPENEXR'] = '1'
os.environ.setdefault('ATTN_BACKEND', 'flash_attn')
os.environ.setdefault('SPARSE_CONV_BACKEND', 'flex_gemm')

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
os.chdir(REPO_ROOT)
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, REPO_ROOT)

HOST = os.environ.get('TRELLIS2_HOST', '0.0.0.0')
PORT = int(os.environ.get('TRELLIS2_PORT', '7860'))

import torch
from PIL import Image

from vram_manager import VRAMGovernor, ensure_low_vram, PIPELINE_TYPE

COND_DIM = 1024
_RES_OF_PTYPE = {'512': '512', '1024_cascade': '1024', '1536_cascade': '1536'}

DINO_REPO = 'facebook/dinov3-vitl16-pretrain-lvd1689m'
RMBG_REPO = 'briaai/RMBG-2.0'


# --- stand-ins for the gated models (used only if real ones are blocked) ----
class _StubDinoV3:
    def __init__(self, model_name=None, image_size=512, **kw):
        self.image_size = image_size

    def to(self, device):
        return self

    def cuda(self):
        return self

    def cpu(self):
        return self

    @torch.no_grad()
    def __call__(self, image):
        b = len(image) if isinstance(image, list) else 1
        n = (int(self.image_size) // 16) ** 2 + 5
        g = torch.Generator(device='cuda').manual_seed(20260520)
        return torch.randn(b, n, COND_DIM, generator=g,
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
        # Return RGBA so app.preprocess_image's alpha handling does not fail.
        return image.convert('RGBA')


def _accessible(repo):
    """True if a file in the HF repo can be fetched with the current creds."""
    try:
        from huggingface_hub import hf_hub_download
        hf_hub_download(repo, 'config.json')
        return True
    except Exception as e:  # noqa: BLE001
        print('[server] %s not accessible: %r' % (repo, e), flush=True)
        return False


def build_pipeline():
    """Build the TRELLIS.2 pipeline. Returns (pipeline, stub_mode: bool)."""
    import trellis2.modules.image_feature_extractor as ife
    import trellis2.pipelines.rembg as rembg_mod
    from trellis2.pipelines import Trellis2ImageTo3DPipeline

    # Only DINOv3 is unavoidable -- it is the trained conditioner. RMBG-2.0
    # has a non-gated fallback (see the real-mode branch), so it does not
    # gate STUB mode.
    stub_mode = not _accessible(DINO_REPO)
    if stub_mode:
        print('[server] === STUB MODE === gated DINOv3 conditioner is not '
              'licensed on this account; using a placeholder conditioner. '
              'Geometry will be meaningless. Accept the licenses for '
              '%s and %s, then restart for real output.'
              % (DINO_REPO, RMBG_REPO), flush=True)
        ife.DinoV3FeatureExtractor = _StubDinoV3
        rembg_mod.BiRefNet = _StubRembg
        # Random stub conditioning can decode to an empty sparse structure;
        # inject a synthetic filled region so generation does not crash.
        _orig_sss = Trellis2ImageTo3DPipeline.sample_sparse_structure

        def _sss(self, cond, resolution, num_samples=1, sampler_params={}):
            coords = _orig_sss(self, cond, resolution, num_samples,
                               sampler_params)
            if coords.shape[0] == 0:
                lo, hi = resolution // 5, resolution * 4 // 5
                pts = [[0, x, y, z]
                       for x in range(lo, hi)
                       for y in range(lo, hi)
                       for z in range(lo, hi)]
                coords = torch.tensor(pts, dtype=torch.int32,
                                      device=self.device)
            return coords

        Trellis2ImageTo3DPipeline.sample_sparse_structure = _sss
    else:
        print('[server] === REAL MODE === DINOv3 conditioner accessible.',
              flush=True)
        # The pipeline config specifies the gated briaai/RMBG-2.0 background
        # remover. If it is not licensed, fall back to the non-gated
        # ZhengPeng7/BiRefNet -- background removal is a preprocessing step
        # (not part of the trained model), so the substitute is fine and the
        # user then only needs the (unavoidable) DINOv3 license.
        if not _accessible(RMBG_REPO):
            _RealBiRefNet = rembg_mod.BiRefNet

            class _BiRefNetFallback(_RealBiRefNet):
                def __init__(self, model_name=RMBG_REPO):
                    print('[server] %s not licensed -> using non-gated '
                          'ZhengPeng7/BiRefNet for background removal.'
                          % model_name, flush=True)
                    super().__init__('ZhengPeng7/BiRefNet')
                    # ZhengPeng7/BiRefNet ships fp16 weights but the rembg
                    # wrapper feeds fp32 input -- force fp32 to match.
                    self.model = self.model.float()

            rembg_mod.BiRefNet = _BiRefNetFallback

    print('[server] loading microsoft/TRELLIS.2-4B ...', flush=True)
    pipeline = Trellis2ImageTo3DPipeline.from_pretrained('microsoft/TRELLIS.2-4B')
    ensure_low_vram(pipeline)
    pipeline.cuda()
    print('[server] pipeline ready (low_vram=%s)' % pipeline.low_vram,
          flush=True)
    return pipeline, stub_mode


def main():
    gov = VRAMGovernor()
    print('[server] ' + gov.status_line(), flush=True)

    pipeline, stub_mode = build_pipeline()

    # A banner shown in the web UI (app.py renders TRELLIS2_SERVER_NOTICE).
    if stub_mode:
        os.environ['TRELLIS2_SERVER_NOTICE'] = (
            '> ⚠️ **STUB MODE** — the gated DINOv3 conditioner '
            '(`%s`) is not licensed on this Hugging Face account, so '
            'generation is **disabled**. Accept its license at huggingface.co '
            '(while logged in), then restart the server for real results.'
            % DINO_REPO)
    else:
        os.environ['TRELLIS2_SERVER_NOTICE'] = ''

    # Importing app builds the gr.Blocks UI (app.demo).
    import app
    import cv2
    from trellis2.renderers import EnvMap

    # Wire the globals that app.py would set in its __main__ block.
    app.pipeline = pipeline
    os.makedirs(app.TMP_DIR, exist_ok=True)
    for i in range(len(app.MODES)):
        app.MODES[i]['icon_base64'] = app.image_to_base64(
            Image.open(app.MODES[i]['icon']))
    app.envmap = {
        name: EnvMap(torch.tensor(
            cv2.cvtColor(cv2.imread('assets/hdri/%s.exr' % name,
                                    cv2.IMREAD_UNCHANGED),
                         cv2.COLOR_BGR2RGB),
            dtype=torch.float32, device='cuda'))
        for name in ('forest', 'sunset', 'courtyard')
    }

    # Integrate the VRAM governor: wrap pipeline.run so an over-budget
    # resolution is downgraded and peak VRAM is tracked. Wrapping the bound
    # method works regardless of how the Blocks event handlers are wired.
    _orig_run = pipeline.run

    def _governed_run(*args, **kwargs):
        if stub_mode:
            # No real conditioner -> output would be meaningless. Refuse
            # clearly instead of returning a garbled model.
            import gradio as gr
            raise gr.Error(
                "Generation is disabled: the gated DINOv3 conditioner is not "
                "licensed on this Hugging Face account, so any output would "
                "be meaningless. Accept its license (click 'Agree and access "
                "repository') for facebook/dinov3-vitl16-pretrain-lvd1689m on "
                "huggingface.co, then restart the server with "
                "trellis2_serve/run_server.sh.")
        ptype = kwargs.get('pipeline_type') or pipeline.default_pipeline_type
        label = _RES_OF_PTYPE.get(ptype, '1024')
        safe_label, warning = gov.resolve_request(label)
        if warning:
            print('[server] ' + warning, flush=True)
        kwargs['pipeline_type'] = PIPELINE_TYPE[safe_label]
        with gov.track('generate@%s' % safe_label):
            return _orig_run(*args, **kwargs)

    pipeline.run = _governed_run

    print('[server] ' + '=' * 56, flush=True)
    print('[server] TRELLIS.2 web UI starting on http://%s:%d' % (HOST, PORT),
          flush=True)
    print('[server] From the Windows host open:  http://localhost:%d' % PORT,
          flush=True)
    print('[server] mode=%s | default resolution=%s'
          % ('STUB' if stub_mode else 'REAL', gov.default_resolution()),
          flush=True)
    print('[server] ' + '=' * 56, flush=True)

    app.demo.launch(server_name=HOST, server_port=PORT,
                    css=app.css, head=app.head, show_error=True)


if __name__ == '__main__':
    main()
