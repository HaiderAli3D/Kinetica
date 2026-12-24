"""Loads the compiled strike rollouts (roll.c), building them with gcc the first time.

    lib = load()          # None: no gcc or no AVX2, and strike.py does the same sums in numpy

The build goes to engine/_build/ (ignored by git) under a name made from the source and the flags,
so a changed source is built again and two processes starting together cannot spoil each other's.
Set KINETICA_NO_KERNEL=1 to do without it.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "roll.c"
# unaligned moves: gcc on Windows does not keep the stack aligned for AVX
FLAGS = ["-O3", "-mavx2", "-mfma", "-ffp-contract=fast", "-fno-math-errno", "-fno-trapping-math", "-shared", "-static-libgcc"]
WINDOWS = ["-Wa,-muse-unaligned-vector-move"]
GCC = ("gcc", r"C:\mingw64\bin\gcc.exe")          # on PATH, or where it is often put on Windows
_kept: dict = {}


def load():
    """The library, or None. Built at most once a process, whatever happens."""
    if "lib" not in _kept:
        _kept["lib"], _kept["why"] = None, ""
        if os.environ.get("KINETICA_NO_KERNEL"):
            _kept["why"] = "switched off"
        else:
            try:
                _kept["lib"] = _open(_build())
            except (OSError, subprocess.SubprocessError, RuntimeError) as e:
                _kept["why"] = str(e)[-400:]
    return _kept["lib"]


def why() -> str:
    """Why there is no library, empty when there is one."""
    load()
    return _kept["why"]


def _build() -> Path:
    flags = FLAGS + (WINDOWS if sys.platform == "win32" else ["-fPIC"])
    name = hashlib.sha256(SOURCE.read_bytes() + " ".join(flags).encode()).hexdigest()[:16]
    out = HERE / "_build" / f"roll-{name}{'.dll' if sys.platform == 'win32' else '.so'}"
    if out.exists():
        return out
    gcc = next((g for g in map(shutil.which, GCC) if g), None)
    if gcc is None:
        raise RuntimeError("gcc was not found")
    out.parent.mkdir(exist_ok=True)
    tmp = out.with_name(f"{out.stem}-{os.getpid()}{out.suffix}")
    r = subprocess.run([gcc, *flags, "-o", str(tmp), str(SOURCE), "-lm"], capture_output=True, text=True, timeout=60,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if r.returncode:
        raise RuntimeError(r.stderr)
    try:
        os.replace(tmp, out)
    except OSError:                                      # another process has just put it there and holds it open
        tmp.unlink(missing_ok=True)
        if not out.exists():
            raise
    return out


def at(a: np.ndarray) -> int:
    """The address of an array for roll(): float64, C order. ndpointer would check the same at ten times the cost, 23 times a call."""
    if a.dtype != np.float64 or not a.flags.c_contiguous:
        raise TypeError("roll() takes float64 arrays in C order")
    return a.ctypes.data


def _open(path: Path):
    lib = ctypes.CDLL(str(path))
    lib.par_size.restype = ctypes.c_long
    lib.usable.restype = ctypes.c_int
    if not lib.usable():
        raise RuntimeError("this processor has no AVX2")
    d = ctypes.c_void_p                                  # addresses of float64 arrays in C order, see at()
    lib.roll.restype = None
    lib.roll.argtypes = [ctypes.c_long] * 3 + [d, d, ctypes.c_long] + [d] * 5 + [ctypes.c_double] * 4 + [d] * 13
    return lib
