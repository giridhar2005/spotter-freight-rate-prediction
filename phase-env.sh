# Source this file from the project root: source phase-env.sh
source .venv/bin/activate
mkdir -p "$PWD/.cache/uv" "$PWD/.cache/tmp" "$PWD/.cache/matplotlib"
export UV_CACHE_DIR="$PWD/.cache/uv"
export TMPDIR="$PWD/.cache/tmp"
export MPLCONFIGDIR="$PWD/.cache/matplotlib"
export PYTHONHASHSEED=42
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export VECLIB_MAXIMUM_THREADS=2
# The pinned macOS ARM64 scikit-learn wheel bundles the OpenMP runtime.
# LightGBM and XGBoost can load it locally without a system-wide installation.
if [ -d "$PWD/.venv/lib/python3.12/site-packages/sklearn/.dylibs" ]; then
    export DYLD_LIBRARY_PATH="$PWD/.venv/lib/python3.12/site-packages/sklearn/.dylibs${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
fi
