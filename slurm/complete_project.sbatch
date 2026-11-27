#!/bin/bash
#SBATCH --job-name=adk_complete
#SBATCH --output=logs/complete_%j.out
#SBATCH --error=logs/complete_%j.err
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G

set -euo pipefail
umask 0027

PROJECT_ROOT=${SLURM_SUBMIT_DIR:?Submit this job from the repository root}
ENV_PREFIX=${ADK_ENV_PREFIX:?Set ADK_ENV_PREFIX to the Conda environment path}
CONFIG=$PROJECT_ROOT/config/default.yaml
PYTHON=$ENV_PREFIX/bin/python
MPIEXEC=$ENV_PREFIX/bin/mpiexec
OPENMP_LIBRARY=$PROJECT_ROOT/build/openmp/libadk_openmp.so
MAX_WORKERS=${ADK_MAX_WORKERS:-8}
REPETITIONS=${ADK_REPETITIONS:-3}

SMOKE_SERIAL=$PROJECT_ROOT/results/smoke3_serial
SMOKE_OPENMP=$PROJECT_ROOT/results/smoke3_openmp
SMOKE_MPI=$PROJECT_ROOT/results/smoke3_mpi
FULL_SERIAL=$PROJECT_ROOT/results/raw/full_serial
FULL_OPENMP=$PROJECT_ROOT/results/raw/full_openmp
FULL_MPI=$PROJECT_ROOT/results/raw/full_mpi
VALIDATE_OPENMP=$PROJECT_ROOT/results/validation_serial_openmp
VALIDATE_MPI=$PROJECT_ROOT/results/validation_serial_mpi
BENCHMARKS=$PROJECT_ROOT/results/benchmarks
FIGURES=$PROJECT_ROOT/results/figures

fail() {
    echo "[FATAL] $*" >&2
    exit 1
}

mkdir -p "$PROJECT_ROOT/logs" "$PROJECT_ROOT/results"
cd "$PROJECT_ROOT"

[[ -s data/adk_equilibrium/adk4AKE.psf ]] || fail "Missing topology; run scripts/download_data.py"
[[ -s data/adk_equilibrium/1ake_007-nowater-core-dt240ps.dcd ]] || fail "Missing trajectory; run scripts/download_data.py"
[[ -x "$PYTHON" ]] || fail "Missing Conda environment: $ENV_PREFIX"
[[ -x "$MPIEXEC" ]] || fail "Missing Conda OpenMPI launcher: $MPIEXEC"
(( MAX_WORKERS >= 4 && MAX_WORKERS <= 8 )) || fail "ADK_MAX_WORKERS must be between 4 and 8"
(( REPETITIONS >= 3 )) || fail "ADK_REPETITIONS must be at least 3"

if [[ -n ${ADK_GCC_MODULE:-} ]]; then
    module load "$ADK_GCC_MODULE"
fi

unset PYTHONPATH
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export OMP_PROC_BIND=close
export OMP_PLACES=cores
export OMP_DYNAMIC=false
export XDG_CACHE_HOME=$PROJECT_ROOT/.cache
export MPLCONFIGDIR=$PROJECT_ROOT/.cache/matplotlib
mkdir -p "$MPLCONFIGDIR" "$XDG_CACHE_HOME/fontconfig"

echo "[complete] job=${SLURM_JOB_ID:-manual} host=$(hostname)"
echo "[complete] project=$PROJECT_ROOT"
echo "[complete] max_workers=$MAX_WORKERS repetitions=$REPETITIONS"
"$PYTHON" --version
"$MPIEXEC" --version
gcc --version | head -1

echo "[complete] Installing editable project and building OpenMP backend"
"$PYTHON" -m pip install --no-build-isolation --no-deps --editable .
"$PYTHON" scripts/build_openmp.py --output "$OPENMP_LIBRARY"
"$PYTHON" -c 'import MDAnalysis, mpi4py, numpy, pandas, matplotlib; print("Dependency imports passed")'

echo "[complete] Dataset preflight"
"$PYTHON" scripts/inspect_dataset.py --config "$CONFIG" --output results/dataset_inspection.json

echo "[complete] Automated tests"
"$PYTHON" -m pytest -q -m 'not mpi'
"$MPIEXEC" -n 2 "$PYTHON" -m pytest -q -m mpi

echo "[complete] Three-method 50-frame correctness gate"
export OMP_NUM_THREADS=1
"$PYTHON" scripts/run_serial.py \
    --config "$CONFIG" --max-frames 50 --output "$SMOKE_SERIAL"
export OMP_NUM_THREADS=2
"$PYTHON" scripts/run_openmp.py \
    --config "$CONFIG" --max-frames 50 --threads 2 \
    --library "$OPENMP_LIBRARY" --output "$SMOKE_OPENMP"
export OMP_NUM_THREADS=1
"$MPIEXEC" -n 2 "$PYTHON" scripts/run_parallel.py \
    --config "$CONFIG" --max-frames 50 --output "$SMOKE_MPI"
"$PYTHON" scripts/validate_outputs.py \
    --reference "$SMOKE_SERIAL" --candidate "$SMOKE_OPENMP" \
    --candidate-label openmp --output results/smoke3_validation_openmp
"$PYTHON" scripts/validate_outputs.py \
    --reference "$SMOKE_SERIAL" --candidate "$SMOKE_MPI" \
    --candidate-label mpi --output results/smoke3_validation_mpi

echo "[complete] Full 4,187-frame serial analysis"
export OMP_NUM_THREADS=1
"$PYTHON" scripts/run_serial.py --config "$CONFIG" --output "$FULL_SERIAL"

echo "[complete] Full 4,187-frame OpenMP analysis with $MAX_WORKERS threads"
export OMP_NUM_THREADS=$MAX_WORKERS
"$PYTHON" scripts/run_openmp.py \
    --config "$CONFIG" --threads "$MAX_WORKERS" \
    --library "$OPENMP_LIBRARY" --output "$FULL_OPENMP"

echo "[complete] Full 4,187-frame MPI analysis with $MAX_WORKERS ranks"
export OMP_NUM_THREADS=1
"$MPIEXEC" -n "$MAX_WORKERS" "$PYTHON" scripts/run_parallel.py \
    --config "$CONFIG" --output "$FULL_MPI"

echo "[complete] Full-output validation"
"$PYTHON" scripts/validate_outputs.py \
    --reference "$FULL_SERIAL" --candidate "$FULL_OPENMP" \
    --candidate-label openmp --output "$VALIDATE_OPENMP"
"$PYTHON" scripts/validate_outputs.py \
    --reference "$FULL_SERIAL" --candidate "$FULL_MPI" \
    --candidate-label mpi --output "$VALIDATE_MPI"

WORKERS=(1 2 4)
if (( MAX_WORKERS >= 8 )); then
    WORKERS+=(8)
fi
echo "[complete] Repeated benchmarks: workers=${WORKERS[*]} repetitions=$REPETITIONS"
"$PYTHON" scripts/run_benchmarks.py \
    --config "$CONFIG" \
    --output "$BENCHMARKS" \
    --library "$OPENMP_LIBRARY" \
    --methods serial openmp mpi \
    --workers "${WORKERS[@]}" \
    --repetitions "$REPETITIONS" \
    --mpiexec "$MPIEXEC"

echo "[complete] Scientific and performance figures"
"$PYTHON" scripts/plot_final.py \
    --results "$FULL_MPI" --benchmarks "$BENCHMARKS" --output "$FIGURES"

echo "[complete] Final completion gate"
"$PYTHON" scripts/summarize_project.py \
    --serial "$FULL_SERIAL" \
    --openmp "$FULL_OPENMP" \
    --mpi "$FULL_MPI" \
    --openmp-validation "$VALIDATE_OPENMP" \
    --mpi-validation "$VALIDATE_MPI" \
    --benchmarks "$BENCHMARKS" \
    --figures "$FIGURES" \
    --output results/project_complete.json

echo "[complete] SUCCESS: $PROJECT_ROOT/results/project_complete.json"
