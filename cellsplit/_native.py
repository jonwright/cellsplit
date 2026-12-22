"""The two native modules, loaded on first use, and their error codes."""
import os

from .c2py_loader import load_native

API_VERSION = 100               # CS_VERSION in include/cellsplit/tomo2d.h
ERR_ARG, ERR_SPACE, ERR_RANGE, ERR_UNSUPPORTED, ERR_DEVICE = -1, -2, -3, -4, -5
_TEXT = {ERR_ARG: "bad argument",
         ERR_SPACE: "a buffer has the wrong size, or out of memory",
         ERR_RANGE: "an input value is outside the allowed range (see Plan.bounds)",
         ERR_UNSUPPORTED: "valid, but not supported by this backend or CPU",
         ERR_DEVICE: "no usable GPU, or a CUDA error"}
_ISA = {0: "scalar", 1: "avx2", 2: "avx512", 100: "cuda"}
BACKENDS = ("cpu", "cuda")
_mods = {}


class CellsplitError(RuntimeError):
    """A negative return code of the C library, in .code (ERR_*)."""

    def __init__(self, code, where):
        RuntimeError.__init__(self, "%s: %s (code %d)" % (where, _TEXT.get(code, "unknown error"), code))
        self.code = code


def check(code, where):
    if code != 0:
        raise CellsplitError(code, where)


def native(backend="cpu"):
    """The c2py23 module of a backend; ImportError if it was not built."""
    if backend not in BACKENDS:
        raise ValueError("backend must be one of %s, not %r" % (", ".join(BACKENDS), backend))
    if backend not in _mods:
        mod = load_native(os.path.dirname(os.path.abspath(__file__)), "_cellsplit_" + backend)
        if mod.version() != API_VERSION:
            raise ImportError("cellsplit: the %s module has API version %d, this package needs %d: rebuild it"
                              % (backend, mod.version(), API_VERSION))
        _mods[backend] = mod
    return _mods[backend]


def cpu_isa():
    """'avx512', 'avx2' or 'scalar': the code the CPU operators run on now
    (the best this CPU has, or the environment variable CELLSPLIT_ISA)."""
    r = native("cpu").isa()
    if r < 0:
        raise CellsplitError(r, "CELLSPLIT_ISA=%s" % os.environ.get("CELLSPLIT_ISA"))
    return _ISA[r]


def cuda_status():
    """'ok', or why backend='cuda' cannot be used here."""
    try:
        r = native("cuda").isa()
    except ImportError as e:
        return "CUDA module not available: " + str(e).splitlines()[0]
    return "ok" if r == 100 else _TEXT.get(r, "error %d" % r)


def cuda_available():
    return cuda_status() == "ok"
