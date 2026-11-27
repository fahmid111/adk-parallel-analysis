#!/bin/bash
#SBATCH --job-name=adk_bench10
#SBATCH --output=logs/benchmark10x_%j.out
#SBATCH --error=logs/benchmark10x_%j.err
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G

# full trajectory, 10 runs per configuration
# serial: 1 process
# openmp and mpi: 1, 2, 4, and 8 workers

set -euo pipefail
umask 0027

PROJECT_ROOT=${SLURM_SUBMIT_DIR:?Submit this job from the repository root}
ENV_PREFIX=${ADK_ENV_PREFIX:?Set ADK_ENV_PREFIX to the Conda environment path}
CONFIG=$PROJECT_ROOT/config/default.yaml
PYTHON=$ENV_PREFIX/bin/python
MPIEXEC=$ENV_PREFIX/bin/mpiexec
OPENMP_LIBRARY=$PROJECT_ROOT/build/openmp/libadk_openmp.so
REPETITIONS=10
EXPECTED_FRAMES=4187
WORKERS=(1 2 4 8)
JOB_ID=${SLURM_JOB_ID:?Submit this script with sbatch}
RESULTS_ROOT=$PROJECT_ROOT/results/benchmarks_10x/job_$JOB_ID

fail() {
    echo "[FATAL] $*" >&2
    exit 1
}

mkdir -p "$PROJECT_ROOT/logs" "$RESULTS_ROOT"
cd "$PROJECT_ROOT"

[[ -s data/adk_equilibrium/adk4AKE.psf ]] || fail "Missing topology; run scripts/download_data.py"
[[ -s data/adk_equilibrium/1ake_007-nowater-core-dt240ps.dcd ]] || fail "Missing trajectory; run scripts/download_data.py"
[[ -x "$PYTHON" ]] || fail "Missing Conda environment: $ENV_PREFIX"
[[ -x "$MPIEXEC" ]] || fail "Missing Conda OpenMPI launcher: $MPIEXEC"
(( SLURM_NTASKS >= 8 )) || fail "This benchmark requires at least 8 allocated CPU tasks"

if [[ -n ${ADK_GCC_MODULE:-} ]]; then
    module load "$ADK_GCC_MODULE"
fi

unset PYTHONPATH
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export OMP_PROC_BIND=close
export OMP_PLACES=cores
export OMP_DYNAMIC=false
export XDG_CACHE_HOME=$PROJECT_ROOT/.cache
export MPLCONFIGDIR=$PROJECT_ROOT/.cache/matplotlib
mkdir -p "$MPLCONFIGDIR" "$XDG_CACHE_HOME/fontconfig"

echo "[benchmark10x] job=$JOB_ID host=$(hostname)"
echo "[benchmark10x] results=$RESULTS_ROOT"
echo "[benchmark10x] frames=$EXPECTED_FRAMES repetitions=$REPETITIONS workers=${WORKERS[*]}"
"$PYTHON" --version
"$MPIEXEC" --version
gcc --version | head -1

echo "[benchmark10x] Installing project and building OpenMP backend"
"$PYTHON" -m pip install --no-build-isolation --no-deps --editable .
"$PYTHON" scripts/build_openmp.py --output "$OPENMP_LIBRARY"

echo "[benchmark10x] Dataset preflight"
"$PYTHON" scripts/inspect_dataset.py \
    --config "$CONFIG" --output "$RESULTS_ROOT/dataset_inspection.json"

echo "[benchmark10x] Running 90 complete analyses"
"$PYTHON" scripts/run_benchmarks.py \
    --config "$CONFIG" \
    --output "$RESULTS_ROOT" \
    --library "$OPENMP_LIBRARY" \
    --methods serial openmp mpi \
    --workers "${WORKERS[@]}" \
    --repetitions "$REPETITIONS" \
    --mpiexec "$MPIEXEC"

echo "[benchmark10x] Validating coverage and generating figures"
"$PYTHON" scripts/summarize_benchmarks.py \
    --benchmarks "$RESULTS_ROOT" \
    --expected-repetitions "$REPETITIONS" \
    --expected-frames "$EXPECTED_FRAMES" \
    --workers "${WORKERS[@]}"

mkdir -p "$PROJECT_ROOT/docs/figures"
cp "$RESULTS_ROOT/figures/00_average_runtime.png" "$PROJECT_ROOT/docs/figures/04_strong_scaling_runtime.png"
cp "$RESULTS_ROOT/figures/00_average_runtime.pdf" "$PROJECT_ROOT/docs/figures/04_strong_scaling_runtime.pdf"
cp "$RESULTS_ROOT/figures/03_average_speedup.png" "$PROJECT_ROOT/docs/figures/05_strong_scaling_speedup.png"
cp "$RESULTS_ROOT/figures/03_average_speedup.pdf" "$PROJECT_ROOT/docs/figures/05_strong_scaling_speedup.pdf"
cp "$RESULTS_ROOT/figures/02_average_efficiency.png" "$PROJECT_ROOT/docs/figures/06_strong_scaling_efficiency.png"
cp "$RESULTS_ROOT/figures/02_average_efficiency.pdf" "$PROJECT_ROOT/docs/figures/06_strong_scaling_efficiency.pdf"
cp "$RESULTS_ROOT/figures/01_efficiency_by_repetition.png" "$PROJECT_ROOT/docs/figures/07_efficiency_by_repetition.png"
cp "$RESULTS_ROOT/figures/01_efficiency_by_repetition.pdf" "$PROJECT_ROOT/docs/figures/07_efficiency_by_repetition.pdf"

echo "[benchmark10x] SUCCESS"
echo "[benchmark10x] completion=$RESULTS_ROOT/benchmark_complete.json"
