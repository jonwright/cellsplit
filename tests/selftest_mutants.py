"""Do the gates catch errors? Wrap the oracle backend with deliberate mutations and run the
gates on each; every mutant must fail the gates listed for it (others are shown for information)."""
import importlib
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from backend import OracleBackend, CSError, O  # noqa: E402
from common import Skip  # noqa: E402

GATES = ["bitexact", "operator", "consistency", "conservation", "astra"]


class Clean(OracleBackend):
    pass


class OffByOne(OracleBackend):
    """one weight in the matrix is 1 too large"""
    def _build(self, p, kind):
        e = OracleBackend._build(self, p, kind)
        if e:
            i, v, w = e[len(e) // 2]
            e[len(e) // 2] = (i, v, w + 1)
        return e


class TransposedRows(OracleBackend):
    """grid rows ordered detector-major instead of angle-major (frames: reversed)"""
    def _build(self, p, kind):
        e = OracleBackend._build(self, p, kind)
        if p.grid:
            f = lambda i: (i % p.ndet) * p.nangle + i // p.ndet
        else:
            f = lambda i: p.nrow - 1 - i
        return sorted((f(i), v, w) for i, v, w in e)


class IgnoreMask(OracleBackend):
    def _build(self, p, kind):
        p.act = [True] * p.nvox
        return OracleBackend._build(self, p, kind)


class WrongTie(OracleBackend):
    """NEAREST: a centre on an edge goes to the lower bin"""
    def _weight(self, fr, kind, t, e0, e1):
        if kind == O.NEAREST:
            return (1 << fr.W) if e0 < t <= e1 else 0
        return O.weights(fr, kind, t, e0, e1)


class WrongLineTie(OracleBackend):
    """LINE with the edge on the ray: full chord instead of half"""
    def _weight(self, fr, kind, t, e0, e1):
        w = O.weights(fr, kind, t, e0, e1)
        if kind == O.LINE and (e0 + e1 - 2 * t) // 2 in (-fr.R, fr.R) and fr.mn == 0:
            return fr.HMX
        return w


class CsrOnlyWrong(OracleBackend):
    """CSR export wrong, operators right"""
    def csr_rc(self, plan, indptr, indices, data, nnz, nthreads):
        rc = OracleBackend.csr_rc(self, plan, indptr, indices, data, nnz, nthreads)
        if nnz:
            data[0] += 1
        return rc


class ThreadDependent(OracleBackend):
    """forward differs with 7 threads"""
    def forward_rc(self, plan, x, y, nthreads):
        rc = OracleBackend.forward_rc(self, plan, x, y, nthreads)
        if nthreads == 7 and len(y):
            y[0] += 1
        return rc


class NoRangeCheck(OracleBackend):
    def forward_rc(self, plan, x, y, nthreads):
        y[:] = 0
        return 0


class LostZero(OracleBackend):
    """weight lost off the detector not recorded"""
    def lost_rc(self, plan, out, nthreads):
        out[:] = 0
        return 0


MUTANTS = [  # (class, gates that must fail)
    (OffByOne, ["bitexact", "operator", "conservation"]),
    (TransposedRows, ["bitexact", "operator"]),
    (IgnoreMask, ["bitexact", "operator", "consistency"]),
    (WrongTie, ["bitexact", "operator"]),
    (WrongLineTie, ["bitexact", "operator"]),
    (CsrOnlyWrong, ["bitexact", "consistency"]),
    (ThreadDependent, ["consistency"]),
    (NoRangeCheck, ["operator"]),
    (LostZero, ["bitexact", "conservation"]),
]


def outcome(mod, be):
    try:
        importlib.import_module("gate_" + mod).run(be, full=False)
        return "pass"
    except Skip:
        return "skip"
    except (AssertionError, CSError):
        return "FAIL"


def main():
    bad = 0
    base = {g: outcome(g, Clean()) for g in GATES}
    print("unmutated oracle: " + " ".join("%s=%s" % kv for kv in base.items()))
    assert all(v != "FAIL" for v in base.values())
    print("%-16s %s" % ("mutant", "  ".join("%-12s" % g for g in GATES)))
    for cls, expect in MUTANTS:
        be = cls()
        res = {g: outcome(g, be) for g in GATES}
        miss = [g for g in expect if res[g] != "FAIL"]
        bad += bool(miss)
        print("%-16s %s  %s" % (cls.__name__, "  ".join("%-12s" % res[g] for g in GATES),
                                "CAUGHT" if not miss else "MISSED by " + ",".join(miss)))
    print("%d mutants not caught by an expected gate" % bad if bad else "all mutants caught")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
