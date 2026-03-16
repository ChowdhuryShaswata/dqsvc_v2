from __future__ import annotations
from collections.abc import Sequence
import itertools
import time

import numpy as np

from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

from qiskit_ibm_runtime.fake_provider import FakeManhattanV2
from qiskit_ibm_runtime import SamplerV2, Batch

from qiskit_machine_learning.state_fidelities import ComputeUncompute
from qiskit_machine_learning.algorithm_job import AlgorithmJob

from qiskit_addon_cutting import partition_problem

from dqsvc.circuit_cutting.functions import (
    generate_cutting_experiments,
    reconstruct_expectation_values,
)


class CuttingComputeUncompute(ComputeUncompute):
    r"""
    This class modifies the ComputeUncompute state fidelity operation to predict the fidelity by
    measuring the expectation value of |0><0| as a SparsePauliOp using the circuit cutting framework, instead of sampling |0><0| directly.
    """

    def __init__(self, sampler, *, options=None, local=False, pass_manager=None):
        super().__init__(
            sampler, options=options, local=local, pass_manager=pass_manager
        )
        self.operator = None

    def create_fidelity_circuit(self, circuit_1, circuit_2):
        fid_circuit = super().create_fidelity_circuit(circuit_1, circuit_2)
        fid_circuit.remove_final_measurements()
        return fid_circuit

    def generate_operator(self, circuit: QuantumCircuit):
        if self.operator is None or self.operator.num_qubits != circuit.num_qubits:
            # Define the observable |0><0| as a Pauli Observable for circuit.num_qubits number of gates.
            pauli_labels = [
                "".join(p) for p in itertools.product("IZ", repeat=circuit.num_qubits)
            ]

            # Assign 1/(2^n) coefficient
            coeff = 1 / (2**circuit.num_qubits)

            coeffs = np.full(len(pauli_labels), coeff, dtype=np.float64)

            self.operator = SparsePauliOp.from_list(list(zip(pauli_labels, coeffs)))

        return self.operator

    def partitioning_strategy(self, circuit: QuantumCircuit, operator):
        # generate labels according to half-half split.
        num_A = circuit.num_qubits // 2
        num_B = circuit.num_qubits - num_A

        partition_list = ["A"] * num_A + ["B"] * num_B
        partition_str = "".join(partition_list)
        print(partition_str)

        partitioned_problem = partition_problem(
            circuit=circuit, partition_labels=partition_str, observables=operator.paulis
        )
        return partitioned_problem

    def _run(
        self,
        circuits_1: QuantumCircuit | Sequence[QuantumCircuit],
        circuits_2: QuantumCircuit | Sequence[QuantumCircuit],
        values_1: Sequence[float] | Sequence[Sequence[float]] | None = None,
        values_2: Sequence[float] | Sequence[Sequence[float]] | None = None,
        **options,
    ) -> list[float]:
        circuits = self._construct_circuits(circuits_1, circuits_2)
        print(f"the number of circuits is {len(circuits)}")

        if len(circuits) == 0:
            raise ValueError(
                "At least one pair of circuits must be defined to calculate the state overlap."
            )

        values = self._construct_value_list(circuits_1, circuits_2, values_1, values_2)

        print(f"the number of values is {len(values)}")

        operator = self.generate_operator(circuits[0])

        for i in range(len(circuits)):
            circuits[i] = circuits[i].assign_parameters(values[i], inplace=False)

        backend = FakeManhattanV2()
        pass_manager = generate_preset_pass_manager(
            optimization_level=1, backend=backend
        )

        partitioned_problems = []
        generated_experiments = []
        isa_subexperiment_sets = []
        for i in range(len(circuits)):
            part_problem = self.partitioning_strategy(circuits[i], operator)
            partitioned_problems.append(part_problem)

            print(f"Circuit {i}: partitioned.")

            subexperiments, coefficients = generate_cutting_experiments(
                circuits=part_problem.subcircuits,
                observables=part_problem.subobservables,
                num_samples=np.inf,
            )
            generated_experiments.append([subexperiments, coefficients])

            print(f"Circuit {i}: cutting experiments generated.")

            isa_subexperiments = {
                label: pass_manager.run(partition_subexpts)
                for label, partition_subexpts in subexperiments.items()
            }

            isa_subexperiment_sets.append(isa_subexperiments)

            print(f"Circuit {i}: ISA transpiled subexperiments generated.")

        print("Circuits prepped.")

        jobs_set = []
        results_set = []
        for isa_subexperiments_set in isa_subexperiment_sets:
            with Batch(backend=backend) as batch:
                sampler = SamplerV2(mode=batch)
                jobs = {
                    label: sampler.run(subsystem_subexpts, shots=2**12)
                    for label, subsystem_subexpts in isa_subexperiments_set.items()
                }
                jobs_set.append(jobs)

            print("A set of jobs sent to the Sampler have been processed.")

            start = time.time()
            results = {label: job.result() for label, job in jobs.items()}
            end = time.time()
            print(f"Result retrieval time: {end-start}s")
            results_set.append(results)

        print("All jobs sent to the Sampler have been processed.")

        start = time.time()
        reconstructed_fidelities = []
        for i in range(len(jobs_set)):
            reconstructed_fidelity_terms = reconstruct_expectation_values(
                results_set[i],
                generated_experiments[i][1],
                partitioned_problems[i].subobservables,
            )

            reconstructed_fidelity = np.dot(
                reconstructed_fidelity_terms, operator.coeffs
            ).real

            reconstructed_fidelities.append(reconstructed_fidelity)

            print(f"Job {i} post-processed.")

        print("All jobs post-processed.")

        end = time.time()

        print(f"Reconstruction time: {end-start}s")

        return reconstructed_fidelities

    def run(
        self,
        circuits_1: QuantumCircuit | Sequence[QuantumCircuit],
        circuits_2: QuantumCircuit | Sequence[QuantumCircuit],
        values_1: Sequence[float] | Sequence[Sequence[float]] | None = None,
        values_2: Sequence[float] | Sequence[Sequence[float]] | None = None,
        **options,
    ) -> AlgorithmJob:

        fidelities = self._run(circuits_1, circuits_2, values_1, values_2)

        job = DummyJob(fidelities)

        return job


class DummyResult:
    def __init__(self, fidelities):
        self.fidelities = fidelities


class DummyJob:
    def __init__(self, fidelities):
        self._result = DummyResult(fidelities)

    def result(self):
        return self._result


cutting_CompUncomp = CuttingComputeUncompute
