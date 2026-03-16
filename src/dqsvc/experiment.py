from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

import numpy as np
import pandas as pd
from qiskit import QuantumCircuit
from qiskit.circuit.library import ZZFeatureMap
from qiskit.primitives import StatevectorSampler as Sampler
from qiskit_machine_learning.utils import algorithm_globals
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

from dqsvc.datasets import DatasetFiles, resolve_dataset_files, resolve_repo_path
from dqsvc.kernels import ParallelizedFidelityQuantumKernel
from dqsvc.paths import RESULTS_DIR
from dqsvc.state_fidelities import CuttingComputeUncompute


DEFAULT_LOG_FILE = RESULTS_DIR / "logs" / "analysis_loop_sizes.log"


@dataclass(slots=True)
class ExperimentConfig:
    dataset: str = "carc"
    features_file: str | Path | None = None
    labels_file: str | Path | None = None
    feature_columns: int = 4
    train_size: int | float = 3
    test_size: int | float = 2
    split_random_state: int = 42
    random_seed: int = 78910
    num_qubits: int | None = None
    reps: int = 1
    entanglement: str = "linear"
    max_circuits_per_job: int | None = 2
    max_workers: int | None = None
    show_plot: bool = False
    save_plot: str | Path | None = None
    log_file: str | Path = DEFAULT_LOG_FILE

    def resolved_log_file(self) -> Path:
        return resolve_repo_path(self.log_file)

    def resolved_save_plot(self) -> Path | None:
        if self.save_plot is None:
            return None
        return resolve_repo_path(self.save_plot)


@dataclass(slots=True)
class ExperimentResult:
    dataset_files: DatasetFiles
    train_kernel: np.ndarray
    test_kernel: np.ndarray
    score: float
    train_shape: tuple[int, ...]
    test_shape: tuple[int, ...]


def build_feature_map(
    *,
    num_qubits: int,
    reps: int,
    entanglement: str,
) -> QuantumCircuit:
    feature_map = QuantumCircuit(num_qubits)
    zz_map = ZZFeatureMap(
        feature_dimension=num_qubits,
        reps=reps,
        entanglement=entanglement,
    )

    for qubit_index in range(num_qubits):
        feature_map.h(qubit_index)

    return feature_map.compose(zz_map).decompose()


def _load_dataset(config: ExperimentConfig) -> tuple[DatasetFiles, pd.DataFrame, np.ndarray]:
    dataset_files = resolve_dataset_files(
        dataset=config.dataset,
        features_file=config.features_file,
        labels_file=config.labels_file,
    )
    features_df = pd.read_csv(dataset_files.features)
    labels_df = pd.read_csv(dataset_files.labels)

    if config.feature_columns <= 0:
        raise ValueError("feature_columns must be a positive integer.")
    if features_df.shape[1] < config.feature_columns:
        raise ValueError(
            f"Requested {config.feature_columns} feature columns, "
            f"but dataset only has {features_df.shape[1]}."
        )

    features_df = features_df.iloc[:, : config.feature_columns]
    labels = labels_df.values.ravel()
    return dataset_files, features_df, labels


def plot_kernel_matrices(
    train_kernel: np.ndarray,
    test_kernel: np.ndarray,
    *,
    save_path: Path | None,
    show_plot: bool,
) -> None:
    if save_path is None and not show_plot:
        return

    matplotlib_cache_dir = RESULTS_DIR / ".matplotlib"
    matplotlib_cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(matplotlib_cache_dir))

    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(10, 5))

    axes[0].imshow(
        np.asmatrix(train_kernel),
        interpolation="nearest",
        origin="upper",
        cmap="Blues",
    )
    axes[0].set_title("Training kernel matrix")

    axes[1].imshow(
        np.asmatrix(test_kernel),
        interpolation="nearest",
        origin="upper",
        cmap="Reds",
    )
    axes[1].set_title("Testing kernel matrix")

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(save_path, bbox_inches="tight")

    if show_plot:
        plt.show()

    plt.close(figure)


def run_dqsvc_experiment(config: ExperimentConfig) -> ExperimentResult:
    dataset_files, features_df, labels = _load_dataset(config)
    algorithm_globals.random_seed = config.random_seed

    x_train, x_test, y_train, y_test = train_test_split(
        features_df,
        labels,
        train_size=config.train_size,
        test_size=config.test_size,
        random_state=config.split_random_state,
    )

    num_qubits = config.num_qubits or features_df.shape[1]
    if num_qubits != features_df.shape[1]:
        raise ValueError(
            "num_qubits must match the number of selected feature columns "
            f"({features_df.shape[1]})."
        )
    if config.max_circuits_per_job is not None and config.max_circuits_per_job <= 0:
        raise ValueError("max_circuits_per_job must be greater than zero.")

    feature_map = build_feature_map(
        num_qubits=num_qubits,
        reps=config.reps,
        entanglement=config.entanglement,
    )
    fidelity = CuttingComputeUncompute(sampler=Sampler())
    quantum_kernel = ParallelizedFidelityQuantumKernel(
        fidelity=fidelity,
        feature_map=feature_map,
        max_circuits_per_job=config.max_circuits_per_job,
        max_workers=config.max_workers,
    )

    train_kernel = quantum_kernel.evaluate(x_vec=x_train)
    test_kernel = quantum_kernel.evaluate(x_vec=x_test, y_vec=x_train)

    classifier = SVC(kernel="precomputed")
    classifier.fit(train_kernel, y_train)
    score = classifier.score(test_kernel, y_test)

    plot_kernel_matrices(
        train_kernel,
        test_kernel,
        save_path=config.resolved_save_plot(),
        show_plot=config.show_plot,
    )

    return ExperimentResult(
        dataset_files=dataset_files,
        train_kernel=train_kernel,
        test_kernel=test_kernel,
        score=score,
        train_shape=x_train.shape,
        test_shape=x_test.shape,
    )
