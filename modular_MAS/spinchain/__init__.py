"""The integrable-spin-chain plugin: two-site Hamiltonian densities h on
C^d (x) C^d whose nearest-neighbour chain is integrable, graded by the
Reshetikhin condition [Q2, Q3] = 0 with gauge-equivalence to catalogued
families detected automatically. Benchmark: d = 2 (fully classified).
Frontier: d = 3. Held out: d = 4 for general-d families."""

import ctypes
import os


def _limit_blas_threads(n: int = 4) -> None:
    """Cap OpenBLAS threads unless the user set OMP_NUM_THREADS.

    The evaluator does many small dense solves (a 4096 x 256 lstsq at d = 4).
    On a 128-core node the default thread count made one d = 4 test ~20x slower
    than with 1-4 threads (measured 9.6 s vs 0.45 s), all of it spin and
    synchronisation. numpy is already imported by the engine when this plugin
    loads, so the environment variable is too late; set the count on the loaded
    library instead. Best effort: silently does nothing if no symbol is found."""
    if os.environ.get("OMP_NUM_THREADS") or os.environ.get("OPENBLAS_NUM_THREADS"):
        return
    try:
        with open("/proc/self/maps") as fh:
            libs = {line.split()[-1] for line in fh if "openblas" in line.lower()}
    except OSError:
        return
    for path in libs:
        try:
            lib = ctypes.CDLL(path)
        except OSError:
            continue
        for sym in ("scipy_openblas_set_num_threads64_", "scipy_openblas_set_num_threads",
                    "openblas_set_num_threads64_", "openblas_set_num_threads"):
            fn = getattr(lib, sym, None)
            if fn is not None:
                fn(ctypes.c_int(n))
                break


import numpy  # noqa: E402,F401  (load BLAS before capping it)

_limit_blas_threads()
