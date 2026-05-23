#!/usr/bin/env python3
"""
Dynamic VRAM budget governor for TRELLIS.2.

TRELLIS.2's pipeline already performs just-in-time per-model offloading
(`low_vram=True`): every sub-model is moved onto the GPU immediately before
its stage runs and back to the CPU immediately after, so only one major model
is GPU-resident at a time. That is the dynamic-VRAM strategy itself -- this
module does NOT reimplement it. Instead it is the governance layer on top:

  * keeps peak GPU memory within a configurable budget (default 20 GB, to
    leave headroom for the Windows host; the RTX 4090 has 24 GB total);
  * picks a safe default generation resolution from a measured VRAM profile;
  * reports per-run peak VRAM and degrades gracefully (downgrades resolution)
    on an over-budget request instead of crashing with a CUDA OOM;
  * frees the CUDA cache between generations.

Configuration (environment variables):
  TRELLIS2_VRAM_BUDGET_GB   peak VRAM budget in GB                (default 20)
  PYTORCH_CUDA_ALLOC_CONF   set by run_server.sh to a WSL2-safe value
                            (`garbage_collection_threshold:0.8`). NOTE: do not
                            use `expandable_segments:True` on WSL2 -- that
                            allocator mode is unstable under WSL2's GPU
                            paravirtualization and fails large allocations.

The measured VRAM profile is loaded from `vram_profile.json` next to this
file when present; otherwise a conservative built-in profile is used.
"""
import os
import gc
import json
import contextlib

import torch

_GB = 1024 ** 3

# Conservative fallback peaks (GB) per pipeline_type, used only when
# vram_profile.json is absent. Real measured values override these.
_BUILTIN_PROFILE = {
    "512": 5.0,
    "1024_cascade": 14.0,
    "1536_cascade": 22.0,
}

# UI resolution label -> pipeline_type used by Trellis2ImageTo3DPipeline.run
PIPELINE_TYPE = {
    "512": "512",
    "1024": "1024_cascade",
    "1536": "1536_cascade",
}

# WSL2-safe allocator configuration (see module docstring).
SAFE_ALLOC_CONF = "garbage_collection_threshold:0.8"


def profile_path():
    return os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "vram_profile.json")


def _load_profile():
    path = profile_path()
    if os.path.exists(path):
        try:
            with open(path) as f:
                data = json.load(f)
            if isinstance(data, dict) and data:
                return {str(k): float(v) for k, v in data.items()}
        except Exception as e:  # noqa: BLE001
            print("[vram] could not read %s (%r); using built-in profile"
                  % (path, e), flush=True)
    return dict(_BUILTIN_PROFILE)


class VRAMGovernor:
    """Budgets and monitors GPU memory for TRELLIS.2 generation."""

    def __init__(self, budget_gb=None, device=0, margin_gb=0.5):
        if budget_gb is None:
            budget_gb = os.environ.get("TRELLIS2_VRAM_BUDGET_GB", "20")
        self.budget_gb = float(budget_gb)
        self.device = device
        self.margin_gb = float(margin_gb)
        self.profile = _load_profile()

    # ---- device memory queries -----------------------------------------
    def total_gb(self):
        return torch.cuda.get_device_properties(self.device).total_memory / _GB

    def free_gb(self):
        free, _ = torch.cuda.mem_get_info(self.device)
        return free / _GB

    def reset_peak(self):
        torch.cuda.reset_peak_memory_stats(self.device)

    def peak_gb(self):
        return torch.cuda.max_memory_allocated(self.device) / _GB

    def free_cache(self):
        gc.collect()
        torch.cuda.empty_cache()

    # ---- budgeting ------------------------------------------------------
    def effective_budget_gb(self):
        """VRAM actually usable now: the smaller of the configured budget and
        what the GPU currently has free, minus a safety margin."""
        return max(2.0, min(self.budget_gb, self.free_gb()) - self.margin_gb)

    def estimated_peak_gb(self, resolution):
        ptype = PIPELINE_TYPE.get(str(resolution), str(resolution))
        return self.profile.get(
            ptype, max(self.profile.values()) if self.profile else 22.0)

    def is_within_budget(self, resolution):
        return self.estimated_peak_gb(resolution) <= self.effective_budget_gb()

    def allowed_resolutions(self):
        budget = self.effective_budget_gb()
        allowed = [r for r in ("512", "1024", "1536")
                   if self.estimated_peak_gb(r) <= budget]
        return allowed or ["512"]  # always offer the lightest option

    def default_resolution(self):
        """Preferred in-budget default: 1024 if it fits (best quality/speed
        balance), otherwise the largest resolution that does fit."""
        allowed = self.allowed_resolutions()
        return "1024" if "1024" in allowed else allowed[-1]

    def resolve_request(self, resolution):
        """Map a requested resolution to one that fits the budget.

        Returns (resolution_to_use, warning_or_None). Downgrades to the
        largest in-budget resolution if the request would exceed budget;
        never raises."""
        resolution = str(resolution)
        if self.is_within_budget(resolution):
            return resolution, None
        fallback = self.default_resolution()
        warning = (
            "Resolution %s needs about %.1f GB, above the %.1f GB budget; "
            "generating at %s (about %.1f GB) instead."
            % (resolution, self.estimated_peak_gb(resolution),
               self.effective_budget_gb(), fallback,
               self.estimated_peak_gb(fallback)))
        return fallback, warning

    # ---- monitoring -----------------------------------------------------
    @contextlib.contextmanager
    def track(self, label="generation"):
        """Free the cache, reset the peak counter, run the block, then report
        peak VRAM and whether it stayed within budget."""
        self.free_cache()
        self.reset_peak()
        try:
            yield self
        finally:
            peak = self.peak_gb()
            status = "within budget" if peak <= self.budget_gb \
                else "OVER BUDGET"
            print("[vram] %s: peak %.2f GB / %.1f GB budget (%s)"
                  % (label, peak, self.budget_gb, status), flush=True)
            self.free_cache()

    def status_line(self):
        return ("[vram] budget=%.1f GB free=%.1f GB total=%.1f GB "
                "default=%s allowed=%s profile=%s"
                % (self.budget_gb, self.free_gb(), self.total_gb(),
                   self.default_resolution(),
                   "/".join(self.allowed_resolutions()),
                   self.profile))


def ensure_low_vram(pipeline):
    """Ensure TRELLIS.2's built-in just-in-time model offloading is on."""
    if not getattr(pipeline, "low_vram", False):
        pipeline.low_vram = True
    return pipeline


if __name__ == "__main__":
    gov = VRAMGovernor()
    print(gov.status_line())
    for r in ("512", "1024", "1536"):
        use, warn = gov.resolve_request(r)
        line = "  request %s -> use %s (est %.1f GB)" % (
            r, use, gov.estimated_peak_gb(r))
        if warn:
            line += "  | " + warn
        print(line)
