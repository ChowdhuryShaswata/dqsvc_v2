import cProfile
import pstats
from pathlib import Path


PROFILING_DIR = Path(__file__).resolve().parent / "profiling"
PROFILE_PATH = PROFILING_DIR / "output.prof"
REPORT_PATH = PROFILING_DIR / "readable_stats2.txt"

# Step 1: Profile and save binary stats
#cProfile.run('cutting_fidelity_test.py', 'output.prof')

# Step 2: Convert to readable text file
with REPORT_PATH.open("w") as f:
    stats = pstats.Stats(str(PROFILE_PATH), stream=f)
    stats.strip_dirs().sort_stats('cumulative').print_stats()
