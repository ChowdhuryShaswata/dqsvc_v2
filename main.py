import multiprocessing as mp

mp.set_start_method(
    "fork"
)  # moved at the top to avoid RuntimeError: context has already been set (caused by other libraries imported)

import logging
import os

from multiprocessing import Process, freeze_support

from source.quantum_kernel_callable import dQSVC_script

if __name__ == "__main__":
    freeze_support()
    # mp.set_start_method("fork", force=True)  # or use this instead
    os.environ['"DIAG_PICKLE"'] = "1"

    # Set up logging

    logging.basicConfig(
        filename="analysis_loop_sizes.log",  # Or any desired name
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        filemode="w",  # Overwrite each run; use "a" to append instead
    )

    # Run dQSVC function
    dQSVC_script()
