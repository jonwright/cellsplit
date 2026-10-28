"""Gate 9: 'fast' family accuracy: CS_STRIP_FAST weights vs the fixed-24 strip
(within 2 ulp of exact) on the same cases; max |diff| <= 2^-12 of a voxel
(DEVELOP.md, precision tiers), or 3 ulp of 2^-W when W is so small that the
representation cannot do better (sample rounding 0.5 ulp + two floor shifts in
the Horner step, up to 1 ulp each). The reference is the fixed-24 strip
(within 2 ulp of 2^-24 of exact), rescaled. Reported per W. No negative weight."""
import numpy as np
from common import cases, fixed_cases, ncases, script_main, sparse_to_dense

LIMIT = 2.0 ** -12


def run(be, full=False):
    n = ncases(80 if full else 20)
    worst, nc = {}, 0
    for c in fixed_cases() + cases(4004, n):
        if c.kind != 4:
            continue
        p = c.plan(be)
        M = sparse_to_dense(*be.csr(p), nmaj=p.nrow, nmin=p.nvox, by_row=True).astype(np.int64)
        import copy
        c24 = copy.copy(c)
        c24.W = 24
        R = np.array(c24.ref(kind=0), dtype=object) / 2.0 ** 24 * 2.0 ** c.W
        assert (M >= 0).all(), "negative fast weight %r" % c
        worst[c.W] = max(worst.get(c.W, 0.0), float(np.abs(M - R).max()) / 2.0 ** c.W)
        nc += 1
    for W, d in worst.items():
        assert d <= max(LIMIT, 3 * 2.0 ** -W), "fast vs strip %.3g at W=%d" % (d, W)
    return "%d fast cases: max |fast - strip| per W: %s (limit %.1e)" % (
        nc, ", ".join("W=%d %.1e" % kv for kv in sorted(worst.items())), LIMIT)


if __name__ == "__main__":
    script_main("accuracy", run)
