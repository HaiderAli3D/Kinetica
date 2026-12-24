"""Kinetica: live simulation of a boxing robot arm.

Every number this package produces is simulated. Nothing has been measured.
"""

__version__ = "0.1.0"
SIMULATED = True

import os as _os

# Before numpy is first loaded, and passed on to every process started from here: the matrices are tiny, and with a maths
# thread per processor core each process sets aside about 0.9 GB of memory instead of 0.1.
_os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
