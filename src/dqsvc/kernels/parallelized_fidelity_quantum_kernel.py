from __future__ import annotations
from typing import List, Tuple
import io
import multiprocessing as mp

from qiskit import qpy
from qiskit.primitives import StatevectorSampler as Sampler

from qiskit_machine_learning.kernels.fidelity_quantum_kernel import (
    FidelityQuantumKernel,
)

from dqsvc.state_fidelities import CuttingComputeUncompute

KernelIndices = List[Tuple[int, int]]

_worker_ctx = {
    "feature_map_bytes": None,
    "feature_map": None,
    "fidelity_ctor_payload": None,
}


def _run_chunk(left_right_chunk):
    """Execute one chunk and return the fidelities list."""
    feature_map = _load_feature_map()
    fidelity = _build_fidelity()
    left, right = left_right_chunk
    n = left.shape[0]
    job = fidelity.run(
        [feature_map] * n,
        [feature_map] * n,
        left,
        right,
    )
    return job.result().fidelities  # list[float]


def _build_fidelity():
    ctor = _worker_ctx["fidelity_ctor_payload"]
    return ctor()


def _worker_init(feature_map_bytes, fidelity_ctor_payload):
    _worker_ctx["feature_map_bytes"] = feature_map_bytes
    _worker_ctx["fidelity_ctor_payload"] = fidelity_ctor_payload
    _worker_ctx["feature_map"] = None  # lazy-load


def _load_feature_map():
    if _worker_ctx["feature_map"] is None:
        bio = io.BytesIO(_worker_ctx["feature_map_bytes"])
        circuits = list(qpy.load(bio))
        if len(circuits) != 1:
            raise RuntimeError(
                "Expected exactly one feature map circuit in QPY payload."
            )
        _worker_ctx["feature_map"] = circuits[0]
    return _worker_ctx["feature_map"]


def _make_default_worker_fidelity():
    return CuttingComputeUncompute(sampler=Sampler())


class ParallelizedFidelityQuantumKernel(FidelityQuantumKernel):
    """
    Parallelization of Qiskit ML's Fidelity Quantum Kernel, designed for use on HPCs.
    Currently parallelizes the kernel entry computation.
    """

    def __init__(self, *args, max_workers: int | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_workers = max_workers

    def _get_kernel_entries(self, left_parameters, right_parameters):
        from concurrent.futures import ProcessPoolExecutor

        if left_parameters.shape[0] == 0:
            return []

        # Serialize feature map
        buf = io.BytesIO()
        qpy.dump([self._feature_map], buf)
        feature_map_bytes = buf.getvalue()

        fidelity_ctor_payload = _make_default_worker_fidelity

        if self.max_circuits_per_job is None:
            job = self._fidelity.run(
                [self._feature_map] * len(left_parameters),
                [self._feature_map] * len(right_parameters),
                left_parameters,
                right_parameters,
            )
            return list(job.result().fidelities)

        m = self.max_circuits_per_job
        tasks = [
            (left_parameters[i : i + m], right_parameters[i : i + m])
            for i in range(0, len(left_parameters), m)
        ]

        try:
            mp_context = mp.get_context("fork")
        except ValueError:
            mp_context = None

        with ProcessPoolExecutor(
            max_workers=self.max_workers,
            initializer=_worker_init,
            initargs=(feature_map_bytes, fidelity_ctor_payload),
            mp_context=mp_context,
        ) as ex:
            results = list(ex.map(_run_chunk, tasks))

        return [f for chunk in results for f in chunk]
