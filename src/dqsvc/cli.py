from __future__ import annotations

import argparse
import logging
import multiprocessing as mp
from multiprocessing import freeze_support
from pathlib import Path
from typing import Sequence

from dqsvc.datasets import available_datasets
from dqsvc.experiment import DEFAULT_LOG_FILE, ExperimentConfig, run_dqsvc_experiment


def _parse_size(value: str) -> int | float:
    try:
        return int(value)
    except ValueError:
        return float(value)


def _set_start_method() -> None:
    try:
        mp.set_start_method("fork")
    except RuntimeError:
        pass


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the distributed QSVC simulation with circuit-cutting-based fidelity evaluation."
    )
    parser.add_argument(
        "--dataset",
        default="carc",
        choices=available_datasets(),
        help="Built-in dataset to load when explicit CSV paths are not provided.",
    )
    parser.add_argument(
        "--features-file",
        type=Path,
        help="Optional path to a feature CSV file. Requires --labels-file as well.",
    )
    parser.add_argument(
        "--labels-file",
        type=Path,
        help="Optional path to a label CSV file. Requires --features-file as well.",
    )
    parser.add_argument(
        "--feature-columns",
        type=int,
        default=4,
        help="How many leading feature columns to keep from the input CSV.",
    )
    parser.add_argument(
        "--train-size",
        type=_parse_size,
        default=3,
        help="Training split size. Accepts either an integer row count or float fraction.",
    )
    parser.add_argument(
        "--test-size",
        type=_parse_size,
        default=2,
        help="Testing split size. Accepts either an integer row count or float fraction.",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=78910,
        help="Seed passed into qiskit-machine-learning's algorithm globals.",
    )
    parser.add_argument(
        "--split-random-state",
        type=int,
        default=42,
        help="Random state used for the sklearn train/test split.",
    )
    parser.add_argument(
        "--reps",
        type=int,
        default=1,
        help="How many repetitions to use in the ZZFeatureMap.",
    )
    parser.add_argument(
        "--entanglement",
        default="linear",
        help="Entanglement pattern passed to ZZFeatureMap.",
    )
    parser.add_argument(
        "--max-circuits-per-job",
        type=int,
        default=2,
        help="Chunk size for kernel-entry evaluation. Use 0 to disable chunking.",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        help="Optional worker cap for the ProcessPoolExecutor used by the custom kernel.",
    )
    parser.add_argument(
        "--save-plot",
        type=Path,
        help="Optional path to save the train/test kernel matrix figure.",
    )
    parser.add_argument(
        "--show-plot",
        action="store_true",
        help="Display the train/test kernel matrix figure after the run completes.",
    )
    parser.add_argument(
        "--log-file",
        type=Path,
        default=DEFAULT_LOG_FILE,
        help="Path for the runtime log file.",
    )
    return parser


def configure_logging(log_file: Path) -> None:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        filename=log_file,
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        filemode="w",
    )


def main(argv: Sequence[str] | None = None) -> int:
    _set_start_method()
    freeze_support()

    parser = build_parser()
    args = parser.parse_args(argv)

    max_circuits_per_job = args.max_circuits_per_job
    if max_circuits_per_job == 0:
        max_circuits_per_job = None

    config = ExperimentConfig(
        dataset=args.dataset,
        features_file=args.features_file,
        labels_file=args.labels_file,
        feature_columns=args.feature_columns,
        train_size=args.train_size,
        test_size=args.test_size,
        split_random_state=args.split_random_state,
        random_seed=args.random_seed,
        reps=args.reps,
        entanglement=args.entanglement,
        max_circuits_per_job=max_circuits_per_job,
        max_workers=args.max_workers,
        show_plot=args.show_plot,
        save_plot=args.save_plot,
        log_file=args.log_file,
    )

    configure_logging(config.resolved_log_file())
    result = run_dqsvc_experiment(config)

    print(f"Dataset: {result.dataset_files.features.parent.name}")
    print(f"Features: {result.dataset_files.features}")
    print(f"Labels: {result.dataset_files.labels}")
    print(f"Train split shape: {result.train_shape}")
    print(f"Test split shape: {result.test_shape}")
    print(f"Train kernel shape: {result.train_kernel.shape}")
    print(f"Test kernel shape: {result.test_kernel.shape}")
    print(f"Precomputed kernel classification test score: {result.score}")
    return 0
