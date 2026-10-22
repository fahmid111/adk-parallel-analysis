# Parallel Analysis and Visualization of an Adenylate Kinase MD Trajectory

This project will analyze a 1.004 microsecond atomistic molecular-dynamics
trajectory of apo adenylate kinase with matched serial and MPI-parallel Python
implementations. It combines a biochemical study of large-scale domain motion
with a controlled investigation of trajectory-analysis scalability.

The project is under active development. This README describes the planned
work; it does not claim that scientific analyses or performance benchmarks
have already been completed.

## Scientific questions

Adenylate kinase contains a relatively stable CORE and two mobile regions: the
AMP-binding NMP domain and ATP-binding LID domain. The analysis will ask:

1. Which residues and domains are most flexible?
2. How does overall protein shape change over the trajectory?
3. Which major conformational states are sampled?
4. How do residue-contact probabilities change across the ensemble?
5. Which calculations benefit from MPI frame decomposition?
6. When do trajectory I/O, MPI communication, and root-only postprocessing
   limit speedup?

The working hypothesis is that NMP and LID fluctuate more than CORE and that
contact-map and coordinate-feature calculations parallelize more effectively
than inexpensive per-frame metrics. This hypothesis will be tested rather than
assumed.

## Dataset

The input is the public *Molecular dynamics trajectory for benchmarking
MDAnalysis* dataset by Sean Seyler and Oliver Beckstein:

- DOI: <https://doi.org/10.6084/m9.figshare.5108170.v1>
- License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- System: apo adenylate kinase, solvent and ions removed
- Trajectory: 4,187 frames, 3,341 atoms, approximately 1.004 microseconds
- Saved interval: 240 ps per frame
- Alignment: frames are superimposed on the CORE domain

Required files:

| Role | Filename | Expected SHA-256 |
| --- | --- | --- |
| Topology | `adk4AKE.psf` | `1aa947d58fb41b6805dc1e7be4dbe65c6a8f4690f0bd7fc2ae03e7bd437085f4` |
| Trajectory | `1ake_007-nowater-core-dt240ps.dcd` | `598fcbcfcc425f6eafbe9997238320fcacc6a4613ecce061e1521732bab734bf` |

Download and verify both files with:

```bash
python scripts/download_data.py --data-dir data
```

The files are saved under `data/adk_equilibrium/`. Raw PSF/DCD files are
intentionally ignored by Git; `data/manifest.json` records their provenance,
download locations, license, and expected hashes.

## Planned analyses

The serial and MPI paths will share the same numerical kernels and selections.

- C-alpha RMSD for CORE, NMP, LID, and the complete protein after CORE fitting
- Mass-weighted whole-protein radius of gyration
- Per-residue C-alpha RMSF using a two-pass distributed algorithm
- Mean C-alpha residue-contact probabilities with configurable sequence-neighbor
  exclusion
- PCA of consistently CORE-aligned C-alpha coordinate features
- KMeans clustering in PCA space with silhouette-based model selection
- Export of the real trajectory frame nearest each cluster centroid

Default domain definitions will remain configurable:

- NMP: residues 30-59
- LID: residues 122-159
- CORE: residues 1-29, 60-121, and 160-214

## Parallel-computing design

Selected trajectory frames will be divided into balanced contiguous blocks.
Every rank will independently open the topology and trajectory and process only
its assigned frames. NumPy-buffer MPI collectives will combine coordinate sums,
RMSF deviations, contact counts, and frame counts. Modest per-frame tables and
PCA feature blocks will be gathered, sorted by original frame index, and
written only by rank zero.

The one-rank MPI implementation will be the primary speedup baseline so that
process counts are compared using identical algorithms. A separate serial
implementation will serve as an independent correctness reference.

## Validation strategy

Full-scale calculations will not begin until small tests pass. Validation will
include:

- synthetic unit tests for decomposition and every numerical kernel;
- exact frame coverage without overlap, including non-divisible frame counts;
- 20-50-frame serial and two-rank MPI smoke tests;
- exact agreement for frame identities, ordering, and contact counts;
- tolerance-based agreement for floating-point time series and reductions;
- structural sanity checks for finite values, symmetry, ranges, PCA dimensions,
  cluster assignments, and representative-frame indices.

No scientific or benchmark result will be reported unless it was actually
computed and validated.

## Benchmark plan

The full validated workload will be run with at least 1, 2, and 4 MPI ranks,
and with 8 ranks when resources allow. Each process count will have at least
three repetitions. Timing will use `MPI.Wtime()` and report the maximum time
across ranks for parallel phases.

The benchmark will preserve individual runs and summarize median runtime,
speedup, and parallel efficiency. Dataset opening, frame reading, scientific
computation, MPI communication, and output writing will be recorded
separately. Root-only PCA, clustering, and plotting will be reported outside
the primary parallel speedup and discussed using Amdahl's law.

## Implementation roadmap

### Phase 1: reproducible foundation

- Establish the repository, environment specification, package layout, and
  configuration file.
- Download the dataset, verify checksums, and inspect topology, trajectory, and
  domain selections.
- Add dataset provenance, licensing, and citation metadata.

### Phase 2: scientific kernels and unit tests

- Implement balanced frame decomposition.
- Implement RMSD, radius of gyration, contact, RMSF, and coordinate-feature
  kernels on synthetic NumPy arrays.
- Test known numerical examples and output schemas.

### Phase 3: serial reference pipeline

- Build the trajectory reader and pure-serial workflow.
- Run a 50-frame smoke test and inspect scientific sanity checks.
- Preserve original trajectory indices and physical time in every output.

### Phase 4: MPI pipeline and equivalence

- Implement rank-local frame processing and collective reductions/gathers.
- Add two-pass distributed RMSF and distributed contact accumulation.
- Run a two-rank smoke test and compare every output with the serial reference.

### Phase 5: postprocessing and biochemical interpretation

- Gather coordinate features and run PCA and conformational clustering.
- Export representative PDB structures.
- Generate publication-quality scientific tables and figures.

### Phase 6: performance study and reporting

- Execute repeated 1-, 2-, 4-, and, if available, 8-rank benchmarks.
- Produce runtime, speedup, efficiency, and timing-breakdown figures.
- Complete methodology, results, limitations, and final-report documents.
- Run the full automated test suite from a clean environment.

## Planned repository layout

```text
adk-parallel-analysis/
|-- config/                 # Scientific selections and runtime settings
|-- data/                   # Manifest plus ignored downloaded trajectory data
|-- docs/                   # Methodology, results, and final report
|-- results/
|   |-- figures/
|   |-- raw/
|   |-- structures/
|   `-- tables/
|-- scripts/                # Download, analysis, postprocessing, benchmarks
|-- src/adk_analysis/       # Reusable scientific and MPI implementation
|-- tests/                  # Unit, integration, validation, and MPI tests
|-- environment.yml
|-- pyproject.toml
`-- README.md
```

## Expected workflow

The commands below describe the target interface. Analysis commands will be
enabled as their corresponding roadmap phases are implemented.

```bash
# Download and verify data (available now)
python scripts/download_data.py --data-dir data

# Create the software environment
conda env create -f environment.yml
conda activate adk-analysis

# Run tests and smoke analyses
pytest -q
python scripts/run_serial.py --config config/default.yaml --max-frames 50
mpiexec -n 2 python scripts/run_parallel.py \
  --config config/default.yaml --max-frames 50

# Run the validated full workflow
mpiexec -n 1 python scripts/run_parallel.py --config config/default.yaml
mpiexec -n 4 python scripts/run_parallel.py --config config/default.yaml
python scripts/run_postprocess.py --config config/default.yaml
python scripts/run_benchmarks.py --config config/default.yaml \
  --processes 1 2 4 8 --repetitions 3
```

## Reproducibility and data policy

- Raw topology and trajectory files are downloaded from Figshare and verified
  against fixed SHA-256 digests.
- Large inputs, runtime caches, and raw benchmark intermediates are excluded
  from version control.
- Configuration, source code, tests, manifests, summary tables, figures, and
  documentation will be versioned where appropriate.
- Randomized methods will use documented fixed seeds.
- Unavailable compute resources will be reported as pending work, never as a
  completed benchmark.

## Citation

If using the trajectory, cite:

> Seyler, S. and Beckstein, O. (2017). *Molecular dynamics trajectory for
> benchmarking MDAnalysis*. Figshare.
> <https://doi.org/10.6084/m9.figshare.5108170.v1>

MDAnalysis and the scientific literature used for the final methods and
interpretation will be cited in the project report.
