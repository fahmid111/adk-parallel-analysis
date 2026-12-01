# Parallel Analysis of an Adenylate Kinase MD Trajectory

This project analyzes a 1.00464-µs molecular-dynamics trajectory of apo
adenylate kinase with pure Serial, shared-memory OpenMP, and
distributed-memory MPI implementations. All three methods perform the same
four scientific tasks: structural alignment, RMSD, radius of gyration, and
RMSF. Parallel outputs are checked numerically against the Serial reference.

## Dataset

The input is the public *Molecular dynamics trajectory for benchmarking
MDAnalysis* dataset by Sean Seyler and Oliver Beckstein.

| Property | Value |
| --- | --- |
| Protein | Apo adenylate kinase |
| Topology | `adk4AKE.psf` |
| Trajectory | `1ake_007-nowater-core-dt240ps.dcd` |
| Frames | 4,187, numbered 0–4,186 |
| Protein atoms | 3,341 |
| Residues and Cα atoms | 214 |
| Saved interval | 0.240 ns |
| Recorded span | 1,004.64 ns |
| Dataset license | CC BY 4.0 |
| DOI | <https://doi.org/10.6084/m9.figshare.5108170.v1> |

The PSF and DCD files are excluded from Git because of their size. Download
and verify them against the recorded SHA-256 checksums with:

```bash
python scripts/download_data.py --data-dir data
```
## Abstract

Molecular dynamics simulations produce many structures that must be analyzed to understand protein motion. In this project, we analyzed a 1.005-µs trajectory of adenylate kinase using serial computing, OpenMP, and MPI. The analysis included structural alignment, root-mean-square deviation (RMSD), radius of gyration, and root-mean-square fluctuation (RMSF). These quantities describe structural changes, protein compactness, and residue flexibility. The LID domain showed the largest motion, followed by the NMP domain, while the CORE remained relatively stable. Both parallel implementations agreed numerically with the serial results within the chosen tolerances. Performance was measured using ten repeated runs with one, two, four, and eight workers. MPI achieved a mean speedup of 6.78 and an efficiency of 84.73% with eight processes, relative to its one-process performance. OpenMP showed little improvement as the number of threads increased because substantial work remained outside its parallel calculations. These results show that distributing trajectory frames with MPI was effective for this analysis.

## Introduction

Proteins move and change shape over time. Molecular dynamics (MD) simulations allow us to study these motions by recording atomic positions throughout a simulation. However, a trajectory contains many structures, and visual inspection alone cannot fully describe how a protein behaves. Numerical analysis is needed to measure structural changes, compactness, and flexibility.

This project examines the motion of adenylate kinase using a trajectory containing 4,187 frames over approximately one microsecond. The protein is divided into three domains: CORE, NMP, and LID.

| Domain | Color in the video | Meaning and role |
| --- | --- | --- |
| **CORE** | Green | The central framework of the protein. It stays relatively stable while the other domains move. |
| **NMP** | Blue | The nucleotide monophosphate-binding domain. It binds AMP and helps position it for the reaction. |
| **LID** | Red | A mobile region that acts like a lid, closing over the ATP-binding site. |

During enzyme activity, NMP and LID open and close relative to the CORE, allowing molecules to bind and products to leave.

We compare the motions of these domains using RMSD and RMSF. RMSD measures how much a structure differs from a reference structure, while RMSF measures how much each residue fluctuates around its average position. We also calculate the radius of gyration to describe changes in the compactness of the complete protein. Before calculating RMSD and RMSF, each frame is aligned to the first frame using the CORE region to remove overall translation and rotation.

Analyzing trajectory frames also provides an opportunity to compare different computing methods. We implemented the same analysis using serial computing, OpenMP, and MPI. OpenMP uses multiple threads within one process, while MPI divides the trajectory frames among multiple processes. The goals are to describe the relative motion of the three protein domains, verify that the parallel methods reproduce the serial results, and measure how analysis time changes as more workers are used. This comparison helps identify which approach works best for the selected dataset and calculations.
## Trajectory visualization


https://github.com/user-attachments/assets/3475287b-706c-4dd6-8836-2914b480f0bf



Adenylate kinase trajectory visualized in VMD, with CORE in green, NMP in blue, and LID in red.

## Scientific calculations

### 1. Structural alignment

Frame 0 is the reference structure. Every analyzed frame is translated and
rotated onto frame 0 with the Kabsch algorithm, using the stable CORE Cα atoms
as the fitting selection. The fitted coordinates are used for RMSD and RMSF,
so whole-protein motion through the simulation box is not counted as internal
protein motion.


### 2. RMSD

RMSD measures the displacement from frame 0 after the CORE fit. Four time
series are calculated:

| Selection | Residues | Cα atoms |
| --- | --- | ---: |
| CORE | 1–29, 60–121, 160–214 | 146 |
| NMP | 30–59 | 30 |
| LID | 122–159 | 38 |
| Complete protein | 1–214 | 214 |

| Selection | Mean RMSD (Å) | Minimum (Å) | Maximum (Å) |
| --- | ---: | ---: | ---: |
| CORE | 2.164219 | 0.000000 | 4.384262 |
| NMP | 11.156469 | 0.000000 | 16.352624 |
| LID | 15.431111 | 0.000000 | 29.889874 |
| Complete protein | 7.978772 | 0.000000 | 14.197776 |

| Domain and complete-protein RMSD |
| --- |
| <p align="center"><img src="docs/figures/01_rmsd.png" alt="Domain and complete-protein RMSD" width="60%"></p> |

### 3. Radius of gyration

The mass-weighted radius of gyration measures the compactness of the complete
protein in each frame. It uses all 3,341 protein atoms and their masses. The
quantity is unchanged by translation or rotation, so it can be evaluated from
the original frame coordinates.

| Mean (Å) | Minimum (Å) | Maximum (Å) |
| ---: | ---: | ---: |
| 19.918965 | 17.204623 | 22.477112 |

| Mass-weighted protein radius of gyration |
| --- |
| <p align="center"><img src="docs/figures/02_radius_of_gyration.png" alt="Mass-weighted protein radius of gyration" width="60%"></p> |

### 4. RMSF

RMSF measures each residue's fluctuation around its mean aligned position over
the complete trajectory. One value is reported for each of the 214 Cα atoms;
the output also labels each residue as CORE, NMP, or LID so domain summaries
can be calculated directly.

| Domain | Cα values | Mean RMSF (Å) | Minimum (Å) | Maximum (Å) |
| --- | ---: | ---: | ---: | ---: |
| CORE | 146 | 1.124593 | 0.494687 | 2.873519 |
| NMP | 30 | 2.679466 | 1.341607 | 3.752135 |
| LID | 38 | 4.308452 | 2.160167 | 6.223413 |

| Per-residue Cα RMSF |
| --- |
| <p align="center"><img src="docs/figures/03_rmsf_domains.png" alt="Per-residue Cα RMSF" width="60%"></p> |

Across this trajectory, LID has the largest RMSD and RMSF, NMP is the next
most mobile region, and CORE is the most stable. These are observations from
this trajectory rather than independent experimental measurements.

## Output files

Each implementation writes the same scientific files:

| File | Contents |
| --- | --- |
| `rmsd.csv` | Frame, time, and four RMSD series |
| `radius_of_gyration.csv` | Frame, time, and mass-weighted radius of gyration |
| `rmsf.csv` | Residue number, residue name, domain, and Cα RMSF |
| `metadata.json` | Dataset selection, alignment, and implementation details |
| `timing.json` | Read, computation, communication, write, analysis, and total times |

Regenerate the three report figures from any complete result directory with:

```bash
python scripts/plot_final.py \
  --results results/raw/full_serial \
  --output docs/figures
```

## Parallel implementations

### Serial

The Serial implementation streams frames in order and is the correctness
reference. The scientific formulas and Kabsch fit are in
[`metrics.py`](src/adk_analysis/metrics.py); the trajectory loop is in
[`serial.py`](src/adk_analysis/serial.py).

### OpenMP

The OpenMP implementation uses one Python process. It loads the selected
coordinates and calls compiled C/OpenMP kernels for batched RMSD, radius of
gyration, and RMSF. Kabsch alignment uses the same implementation as Serial.
The main files are [`openmp.py`](src/adk_analysis/openmp.py) and
[`openmp_kernels.c`](src/adk_analysis/openmp_kernels.c).

### MPI

MPI divides the frame indices into balanced contiguous blocks. Each rank reads
and analyzes its own frames. RMSF uses two distributed passes: the first
reduces aligned coordinate sums to a global mean, and the second reduces
squared deviations around that mean. Rank 0 orders the frame results and
writes the shared output files. See
[`parallel.py`](src/adk_analysis/parallel.py).

## Correctness and performance

The validation code compares frame identity, all RMSD columns, radius of
gyration, per-residue RMSF, schemas, and scientific value ranges. A workflow
fails if OpenMP or MPI differs from the Serial reference beyond the configured
floating-point tolerances.

| Comparison | Result | Checks passed |
| --- | --- | ---: |
| Serial versus OpenMP | PASS | 16/16 |
| Serial versus MPI | PASS | 16/16 |

Strong scaling uses each method's one-worker implementation as its own
baseline:

```text
speedup(p)    = analysis_time(1) / analysis_time(p)
efficiency(p) = speedup(p) / p
```

### Strong-scaling results

SLURM job `7155456` performed 90 full-trajectory analyses of the current
four-calculation workload: ten Serial runs and ten runs at each OpenMP and MPI
worker count. Every run analyzed all 4,187 frames. Values are mean ± sample
standard deviation across the ten paired repetitions.

| Method | Workers | Mean analysis time (s) | Mean speedup | Mean efficiency |
| --- | ---: | ---: | ---: | ---: |
| Serial | 1 | 2.253392 ± 0.010596 | — | — |
| OpenMP | 1 | 0.707709 ± 0.006312 | 1.0000 ± 0.0000 | 100.00% ± 0.00% |
| OpenMP | 2 | 0.691791 ± 0.005920 | 1.0230 ± 0.0078 | 51.15% ± 0.39% |
| OpenMP | 4 | 0.682075 ± 0.004379 | 1.0376 ± 0.0130 | 25.94% ± 0.32% |
| OpenMP | 8 | 0.685520 ± 0.004215 | 1.0324 ± 0.0111 | 12.91% ± 0.14% |
| MPI | 1 | 2.275067 ± 0.010289 | 1.0000 ± 0.0000 | 100.00% ± 0.00% |
| MPI | 2 | 1.166812 ± 0.004214 | 1.9498 ± 0.0122 | 97.49% ± 0.61% |
| MPI | 4 | 0.610199 ± 0.003953 | 3.7285 ± 0.0214 | 93.21% ± 0.54% |
| MPI | 8 | 0.336122 ± 0.014038 | 6.7786 ± 0.2689 | 84.73% ± 3.36% |


| Runtime | Speedup |
| --- | --- |
| ![Strong-scaling runtime](docs/figures/04_strong_scaling_runtime.png) | ![Strong-scaling speedup](docs/figures/05_strong_scaling_speedup.png) |

| Parallel efficiency |
| --- |
| <p align="center"><img src="docs/figures/06_strong_scaling_efficiency.png" alt="Strong-scaling efficiency" width="60%"></p> |

| Efficiency by repetition |
| --- |
| ![Efficiency for every repetition](docs/figures/07_efficiency_by_repetition.png) |

MPI retains 84.73% mean efficiency at eight ranks. OpenMP shows little
thread-only speedup because trajectory reading, Kabsch alignment, and output
operations remain serial or outside the compiled parallel kernels, while the
remaining per-frame numerical kernels are relatively small.

The ten-repetition job runs Serial once per repetition and OpenMP and MPI
with 1, 2, 4, and 8 workers. It reports individual repetition results,
along with the mean and sample standard deviation. Fresh performance results
are written to the submitted job's result directory, ensuring that all
measurements correspond to the current four-calculation workload.

The published aggregate values are also available in
[`benchmarks/job_7155456_efficiency_summary.csv`](benchmarks/job_7155456_efficiency_summary.csv).

## Reproduce the project

### 1. Clone and create the environment

```bash
git clone https://github.com/fahmid111/adk-parallel-analysis.git
cd adk-parallel-analysis

conda env create --file environment.yml
conda activate adk-analysis
python -m pip install --no-build-isolation --no-deps --editable .
```

### 2. Download and inspect the dataset

```bash
python scripts/download_data.py --data-dir data
python scripts/inspect_dataset.py \
  --config config/default.yaml \
  --output results/dataset_inspection.json
```

### 3. Run the complete workflow

```bash
ADK_ENV_PREFIX="$CONDA_PREFIX" \
sbatch --account=YOUR_ACCOUNT --partition=YOUR_PARTITION \
  slurm/complete_project.sbatch
```

If the cluster requires a compiler module, also set it during submission, for
example `ADK_GCC_MODULE=gcc/13.3.0`.

This performs the preflight, compiles the OpenMP backend, runs tests, validates
a 50-frame smoke test, analyzes all 4,187 frames with all three methods,
validates the full outputs, runs repeated scaling experiments, creates figures,
and writes `results/project_complete.json`.

### 4. Run the ten-repetition scaling experiment

```bash
ADK_ENV_PREFIX="$CONDA_PREFIX" \
sbatch --account=YOUR_ACCOUNT --partition=YOUR_PARTITION \
  slurm/benchmark_10x.sbatch
```

| Method | Workers | Repetitions | Frames per run |
| --- | --- | ---: | ---: |
| Serial | 1 process | 10 | 4,187 |
| OpenMP | 1, 2, 4, 8 threads | 10 each | 4,187 |
| MPI | 1, 2, 4, 8 ranks | 10 each | 4,187 |

The output directory is `results/benchmarks_10x/job_<SLURM_JOB_ID>/`. It
contains per-run timings, per-repetition efficiency, summary statistics, logs,
figures, and a completion record.

Monitor the job with:

```bash
squeue -j <JOB_ID>
tail -f logs/benchmark10x_<JOB_ID>.out
```

## Run one implementation

```bash
python scripts/build_openmp.py

python scripts/run_serial.py \
  --config config/default.yaml \
  --output results/manual_serial

python scripts/run_openmp.py \
  --config config/default.yaml \
  --threads 8 \
  --library build/openmp/libadk_openmp.so \
  --output results/manual_openmp

mpiexec -n 8 python scripts/run_parallel.py \
  --config config/default.yaml \
  --output results/manual_mpi
```

## Repository structure

```text
adk-parallel-analysis/
├── benchmarks/              recorded scaling summary
├── config/                  analysis selections and frame range
├── data/                    manifest; downloaded trajectory is ignored
├── docs/figures/            figures embedded in this report
├── scripts/                 run, validate, benchmark, and plotting tools
├── slurm/                   complete and ten-run jobs
├── src/adk_analysis/        scientific and parallel implementations
├── tests/                   numerical, output, backend, and MPI tests
├── environment.yml          Conda environment
├── pyproject.toml           Python package metadata
└── README.md                project report and run guide
```


## References

1. Seyler, S. and Beckstein, O. *Molecular dynamics trajectory for benchmarking MDAnalysis*. <https://doi.org/10.6084/m9.figshare.5108170.v1>
2. Beckstein, O. et al. *Zipping and Unzipping of Adenylate Kinase*. <https://pmc.ncbi.nlm.nih.gov/articles/PMC2803350/>
3. Michaud-Agrawal, N. et al. *MDAnalysis: A Toolkit for the Analysis of Molecular Dynamics Simulations*. <https://pmc.ncbi.nlm.nih.gov/articles/PMC3144279/>
