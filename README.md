Distributed Quantum Support Vector Classifier research workspace built around Qiskit, a custom circuit-cutting-based state fidelity, and a parallelized fidelity kernel.

The repository has been reorganized so the runnable code lives under `src/`, debugging artifacts live under `debugging/`, and older exploratory scripts/notebooks are kept out of the root.

## Setup

This project is currently pinned to Python `3.14.3` in the conda environment file.

Create the environment from scratch:

```bash
conda env create -f environment.yml
conda activate dqsvc_v2
```

If you already have the environment, update it in place:

```bash
conda env update -f environment.yml --prune
conda activate dqsvc_v2
```

The environment installs the local package in editable mode, so all of these should work from the repo root:

```bash
python main.py --help
python -m dqsvc --help
dqsvc --help
```

If you prefer plain pip in an existing Python `3.14` environment:

```bash
pip install -r requirements.txt
pip install -e .
```

## Project Layout

- `src/dqsvc/`: core runtime package.
- `src/dqsvc/cli.py`: command-line entry point.
- `src/dqsvc/experiment.py`: dataset loading, feature-map construction, kernel evaluation, and QSVC scoring.
- `src/dqsvc/state_fidelities/`: custom `ComputeUncompute` implementation that uses circuit cutting.
- `src/dqsvc/kernels/`: parallelized fidelity-kernel implementation.
- `datasets/`: bundled CARC, CYP2D6, DILI, and HIA datasets.
- `debugging/`: diagnostic scripts and saved profiling output.
- `research/legacy/`: older one-off scripts kept for reference.
- `notebooks/`: exploratory notebooks.
- `results/`: saved figures, logs, and run artifacts.
- `docs/assets/`: moved static images from the old root layout.

## Main Entry Point

The main supported entry point is:

```bash
python main.py
```

That runs the packaged CLI from `src/dqsvc` and keeps the old `main.py` workflow intact for convenience.

By default it:

- loads the built-in `carc` dataset,
- keeps the first 4 feature columns,
- creates a 4-qubit `ZZFeatureMap`,
- uses the custom circuit-cutting fidelity primitive,
- evaluates the parallelized fidelity kernel,
- trains an `SVC(kernel="precomputed")`,
- writes logs to `results/logs/analysis_loop_sizes.log`.

## Useful CLI Options

Show the full list:

```bash
python main.py --help
```

Most useful options:

- `--dataset {carc,cyp2d6,dili,hia}`: choose a bundled dataset.
- `--features-file PATH --labels-file PATH`: run on your own CSV files instead of a bundled dataset.
- `--feature-columns N`: keep the first `N` feature columns.
- `--train-size VALUE` and `--test-size VALUE`: accept either row counts or fractions.
- `--reps N`: number of repetitions in the `ZZFeatureMap`.
- `--entanglement PATTERN`: passed directly to `ZZFeatureMap`.
- `--max-circuits-per-job N`: chunk size for kernel evaluation. Use `0` to disable chunking.
- `--max-workers N`: cap the process pool used by the parallel kernel.
- `--save-plot PATH`: save the train/test kernel matrix figure.
- `--show-plot`: display the figure interactively.
- `--log-file PATH`: choose a different runtime log file.

## Example Commands

Run the default CARC workflow:

```bash
python main.py
```

Run a smaller smoke-style experiment and save the kernel matrices:

```bash
python main.py --train-size 2 --test-size 1 --save-plot results/smoke-kernel.png
```

Switch to a different bundled dataset:

```bash
python main.py --dataset hia --feature-columns 4
```

Disable kernel chunking to compare against the serial path:

```bash
python main.py --max-circuits-per-job 0
```

Run with your own CSV files:

```bash
python main.py \
  --features-file path/to/features.csv \
  --labels-file path/to/labels.csv \
  --feature-columns 4
```

## Notes

- The quantum-kernel evaluation path is computationally heavy. Even small runs can take a while because the workflow includes circuit construction, transpilation, circuit cutting, and expectation-value reconstruction.
- Saved plots and logs now stay out of the repository root.
- The `research/legacy/` scripts are kept for reference; the packaged CLI is the supported path going forward.


