"""Gate 1: CSR and CSC == oracle.matrix entry by entry (nnz, lost, plan_frames_q too)."""
import numpy as np
from common import cases, fixed_cases, ncases, sparse_to_dense, script_main, O


def run(be, full=False):
    n = ncases(300 if full else 60)
    nent = nnz = ncase = 0
    for i, c in enumerate(fixed_cases() + cases(1001, n)):
        M = c.ref()
        plans = [("plan", c.plan(be))]
        if c.geom == "frames":
            plans.append(("plan_q", c.plan_q(be)))
        for nm, p in plans:
            ctx = "case %d %s %r" % (i, nm, c)
            assert be.nnz(p) == np.count_nonzero(M), "nnz " + ctx
            for form, by_row, sp in (("csr", True, be.csr(p)), ("csc", False, be.csc(p))):
                D = sparse_to_dense(*sp, nmaj=p.nrow if by_row else p.nvox,
                                    nmin=p.nvox if by_row else p.nrow, by_row=by_row)
                if not np.array_equal(D, M):
                    r, v = np.argwhere(D != M)[0]
                    raise AssertionError("%s differs at row %d voxel %d: got %d want %d; %s"
                                         % (form, r, v, D[r, v], M[r, v], ctx))
            if p.grid and c.kind == 0:      # lost: header leaves LINE/NEAREST plans undefined
                want = np.zeros(p.nvox, np.int64)
                S = M
                act = np.ones(p.nvox, bool) if c.mask is None else c.mask != 0
                want[act] = (len(c.theta) << c.W) - S.sum(axis=0)[act]
                assert np.array_equal(be.lost(p), want), "lost " + ctx
            elif not p.grid:
                assert be.lost_rc(p, np.zeros(p.nvox, np.int64), 1) == -1, "lost on frames " + ctx
        nent += M.size
        nnz += int(np.count_nonzero(M))
        ncase += 1
    return "%d cases, %d entries (%d nonzero) CSR+CSC+lost identical to oracle" % (ncase, nent, nnz)


if __name__ == "__main__":
    script_main("bitexact", run)
