Workspace for testing ideas for the development of a Distributed Quantum Support Vector Classifier using Qiskit.

## Environment

Using Python 3.14.3. 

When using conda, create an environment using the provided `environment.yml` file:

```bash
conda env create -f environment.yml
```

If directly using Python 3.14.3, install dependencies using pip:

```bash
pip install -r requirements.txt
```

## How to Use

The `main.py` script runs and calls the distributed QSVC script in its current form with logging and parallelization support.
The distributed QSVC script function can be found under `source/quantum_kernel_callable.py`. Instructions for modifying the data source, number of training and test points, and number of features are provided in that file.
Execution mode (cutting, logging, monolithic), can be set under `functions/cutting_CompUncomp` by switching between the function import modes. Circuit generation and reconstruction can be treated separately.



