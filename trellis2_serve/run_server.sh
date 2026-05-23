#!/usr/bin/env bash
# Launch the TRELLIS.2 Gradio server.
# Reachable from the Windows host browser at http://localhost:7860
# (WSL2 forwards localhost into the distro).
#
# Optional overrides (env vars):
#   TRELLIS2_VRAM_BUDGET_GB   peak VRAM budget        (default 20)
#   TRELLIS2_PORT             listen port             (default 7860)
#   TRELLIS2_HOST             bind address            (default 0.0.0.0)
set -e

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(dirname "$HERE")"
CONDA_DIR="$HOME/trellis2/miniconda3"

source "$CONDA_DIR/etc/profile.d/conda.sh"
conda activate trellis2

export CUDA_HOME="$CONDA_PREFIX"
export PATH="$CUDA_HOME/bin:$PATH"
export LIBRARY_PATH="/usr/lib/wsl/lib:$CUDA_HOME/lib:${LIBRARY_PATH:-}"
export LD_LIBRARY_PATH="/usr/lib/wsl/lib:$CUDA_HOME/lib:${LD_LIBRARY_PATH:-}"
export TORCH_CUDA_ARCH_LIST="8.9"
export PYTORCH_CUDA_ALLOC_CONF="garbage_collection_threshold:0.8"
export OPENCV_IO_ENABLE_OPENEXR="1"
export TRELLIS2_VRAM_BUDGET_GB="${TRELLIS2_VRAM_BUDGET_GB:-20}"
export TRELLIS2_HOST="${TRELLIS2_HOST:-0.0.0.0}"
export TRELLIS2_PORT="${TRELLIS2_PORT:-7860}"

cd "$REPO"
echo "[run_server] TRELLIS.2 server -> http://localhost:${TRELLIS2_PORT}  (VRAM budget ${TRELLIS2_VRAM_BUDGET_GB} GB)"

# Supervisor loop. The server exits with code 42 when the "Free VRAM" button is
# used -- that fully releases GPU memory. parked_server.py then holds the web
# port with a no-GPU reload page and exits 0 when Reload is clicked, which
# restarts the server here. Any other exit code stops the supervisor.
set +e
while true; do
    python "$HERE/server.py"
    code=$?
    if [ "$code" -eq 42 ]; then
        echo "[run_server] VRAM freed; serving the parked reload page..."
        python "$HERE/parked_server.py"
    else
        echo "[run_server] server exited (code ${code}); stopping supervisor."
        break
    fi
done
