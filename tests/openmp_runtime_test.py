"""On macOS, jax-finufft must keep working when another libomp is in the process,
e.g. Homebrew NumPy through OpenBLAS (finufft#942)."""

import os
import pathlib
import subprocess
import sys

import pytest

from jax_finufft import jax_finufft_cpu

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="macOS only")

# The wheel build installs Homebrew libomp.
FOREIGN_LIBOMP = pathlib.Path("/opt/homebrew/opt/libomp/lib/libomp.dylib")

# Load and start the foreign runtime first, as NumPy does. RTLD_GLOBAL makes dyld
# bind its weak symbols as for a linked dependency; the ctypes default, RTLD_LOCAL,
# hides the bug. Idle gaps let the worker threads suspend: with a second exported
# libomp, one copy's suspend code runs on the other's state and crashes or hangs.
SCRIPT = """
import ctypes, sys, time
ctypes.CDLL(sys.argv[1], mode=ctypes.RTLD_GLOBAL).omp_get_max_threads()
import numpy as np
from jax_finufft import nufft1, options
rng = np.random.default_rng(0)
x = rng.uniform(-np.pi, np.pi, 2000)
c = rng.standard_normal(2000) + 1j * rng.standard_normal(2000)
ref = np.exp(1j * np.outer(np.arange(-32, 32), x)) @ c
for _ in range(3):
    f = np.asarray(nufft1(64, c, x, eps=1e-12, opts=options.Opts(nthreads=2)))
    err = np.linalg.norm(f - ref) / np.linalg.norm(ref)
    assert err < 1e-10, err
    time.sleep(0.5)
"""


def openmp_exports(path):
    names = subprocess.run(
        ["nm", "-gUj", path], capture_output=True, text=True, check=True
    ).stdout.split()
    return [n for n in names if n.startswith("_omp_") or "_kmp" in n]


def test_no_exported_openmp_symbols():
    assert openmp_exports(jax_finufft_cpu.__file__) == []
    # The check must find the symbols that a non-hidden runtime exports.
    if FOREIGN_LIBOMP.exists():
        assert openmp_exports(FOREIGN_LIBOMP)


def test_no_private_libomp_dylib():
    deps = subprocess.run(
        ["otool", "-L", jax_finufft_cpu.__file__],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert ".dylibs/libomp" not in deps, deps


@pytest.mark.skipif(not FOREIGN_LIBOMP.exists(), reason="no Homebrew libomp found")
def test_second_libomp_in_process():
    run = subprocess.run(
        [sys.executable, "-c", SCRIPT, str(FOREIGN_LIBOMP)],
        # Workers suspend at once, whatever the caller's KMP_BLOCKTIME.
        env={**os.environ, "KMP_BLOCKTIME": "0", "JAX_ENABLE_X64": "1"},
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert run.returncode == 0, run.stderr
