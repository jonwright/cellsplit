"""Run all gates on the backend in CELLSPLIT_BACKEND; summary table; exit 1 on any failure."""
import importlib
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from backend import get_backend, CSError  # noqa: E402
from common import Skip  # noqa: E402

GATES = ["bitexact", "operator", "adjoint", "consistency", "conservation", "astra", "sizes", "powder", "accuracy", "masked"]


def main():
    full = '--full' in sys.argv
    be = get_backend()
    print("backend: %s   mode: %s" % (be.name, "full" if full else "quick"))
    rows, bad = [], 0
    for g in GATES:
        t0 = time.time()
        try:
            st, msg = "PASS", importlib.import_module("gate_" + g).run(be, full=full)
        except Skip as e:
            st, msg = "SKIP", str(e)
        except (AssertionError, CSError) as e:
            st, msg, bad = "FAIL", str(e)[:300], bad + 1
        rows.append((g, st, time.time() - t0, msg))
    for g, st, t, msg in rows:
        print("%-12s %-5s %6.1fs  %s" % (g, st, t, msg))
    print("total %.1fs" % sum(r[2] for r in rows))
    print("%d failed" % bad if bad else "all gates passed (skips are not passes)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
