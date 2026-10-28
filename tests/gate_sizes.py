"""Gate 7: cs_tomo2d_sizes == counts from the oracle matrix (nnz, runs, bytes per layout)."""
from backend import expected_sizes
from common import cases, fixed_cases, ncases, script_main


def run(be, full=False):
    n = ncases(80 if full else 20)
    for i, c in enumerate(fixed_cases() + cases(3003, n)):
        M, p = c.ref(), c.plan(be)
        ent = [(r, v, int(M[r, v])) for r in range(M.shape[0]) for v in range(M.shape[1]) if M[r, v]]
        want = expected_sizes(ent, M.shape[0], c.W)
        got = be.sizes(p)
        assert got == want, "sizes %r != %r; case %d %r" % (got, want, i, c)
    return "%d+fixed cases: nnz, runs and layout bytes exact" % n


if __name__ == "__main__":
    script_main("sizes", run)
