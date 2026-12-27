import os
import numba

# Compiled code is kept on disk only for installed copies of the package. Numba does not notice when a
# function called from another file changes, so a source checkout under development could run old code.
_INSTALLED = any(part in ("site-packages", "dist-packages")
                 for part in os.path.abspath(__file__).split(os.sep))


def jit(function):
    """Compile with Numba and, if possible, keep the result for later sessions."""
    if _INSTALLED:
        try:
            return numba.jit(nopython=True, cache=True)(function)
        except RuntimeError:  # no folder where the compiled code can be written
            pass
    return numba.jit(nopython=True)(function)
