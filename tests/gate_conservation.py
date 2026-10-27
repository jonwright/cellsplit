"""Gate 5: grid STRIP plans: for every active voxel, CSR column sum + lost == nangle * 2^W."""
import numpy as np
from common import cases, ncases, script_main, sparse_to_dense, Case


def run(be, full=False):
    n = ncases(100 if full else 30)
    nvox = nlost = 0
    for i, c in enumerate(cases(5005, 6 * n)):
        if c.geom != "grid" or c.kind != 0:
            continue
        p = c.plan(be)
        D = sparse_to_dense(*be.csr(p), nmaj=p.nrow, nmin=p.nvox, by_row=True)
        lost = be.lost(p)
        act = np.ones(p.nvox, bool) if c.mask is None else c.mask != 0
        tot = D.sum(axis=0) + lost
        want = len(c.theta) << c.W
        assert np.all(lost >= 0), "negative lost; case %d" % i
        bad = np.nonzero(act & (tot != want))[0]
        assert len(bad) == 0, "voxel %d: sum %d + lost %d != %d; case %d %r" % (
            bad[0], D.sum(axis=0)[bad[0]], lost[bad[0]], want, i, c)
        nvox += int(act.sum())
        nlost += int((lost[act] > 0).sum())
    assert nvox > 0
    return "%d active voxels conserved (%d with weight lost off the detector)" % (nvox, nlost)


if __name__ == "__main__":
    script_main("conservation", run)
