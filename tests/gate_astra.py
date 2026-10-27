"""Gate 6: weights / 2^W (strip also / width) vs ASTRA CPU matrices, check_astra-style problems
(grid 'parallel' and trajectory 'parallel_vec'). Max |diff| in float32 eps, strip and line
separately; line ties excluded as in checks/check_fixed_tomo2d.py. Assert strip < 64 eps; line is
reported only."""
import math
import random
from fractions import Fraction as F
import numpy as np
from common import script_main, Skip, sparse_to_dense, ncases, Case

EPS32 = 2.0 ** -23
STRIP_LIMIT = 64


def run(be, full=False):
    try:
        import astra
        import check_astra as CA
    except ImportError as e:
        raise Skip("ASTRA not importable (%s)" % e)
    n = ncases(12 if full else 6)
    rng = random.Random(17)
    worst = {0: 0.0, 1: 0.0, 3: 0.0}
    for trial in range(n):
        n0, n1 = rng.randint(1, 6), rng.randint(1, 6)
        w = rng.choice([1.0, 0.5, 2.0, 1.25])
        geom = "grid" if trial % 2 == 0 else "frames"
        thetas = [0.0, math.pi / 2, math.pi / 4] + [rng.uniform(0, 2 * math.pi) for _ in range(5)]
        span = max(n0, n1) * 1.5 / w
        kw = dict(n0=n0, n1=n1, mask=None, geom=geom, G=24, W=24, width=w)
        if geom == "grid":
            ndet = int(span) * 2 + 2
            kw.update(theta=thetas, ndet=ndet)
            pg = astra.create_proj_geom('parallel', w, ndet, np.array(thetas))
        else:
            fth = [rng.choice(thetas) for _ in range(40)]
            dty = [rng.uniform(-span, span) * w for _ in fth]
            kw.update(theta=fth, dty=dty)
            c, s = np.cos(fth), np.sin(fth)
            vec = np.c_[s, -c, np.array(dty) * c, np.array(dty) * s, w * c, w * s]
            pg = astra.create_proj_geom('parallel_vec', 1, vec)
        for kind, name in ((0, 'strip'), (1, 'line'), (3, 'linear')):
            c = Case(kind=kind, **kw)
            p = c.plan(be)
            M = sparse_to_dense(*be.csr(p), nmaj=p.nrow, nmin=p.nvox, by_row=True)
            Wa = CA.astra_matrix(name, n0, n1, F(-n1, 2), F(n0, 2), F(1), pg)
            ours = M.astype(float) / 2.0 ** 24 / (w if kind == 0 else 1.0)
            d = np.abs(Wa - ours) / EPS32
            if kind == 1:                       # ties: ASTRA picks a side
                d[np.abs(np.abs(Wa - ours) - ours) < 1e-6] = 0
            worst[kind] = max(worst[kind], d.max())
    assert worst[0] < STRIP_LIMIT, "strip max |diff| %.1f eps >= %d" % (worst[0], STRIP_LIMIT)
    assert worst[3] < STRIP_LIMIT, "joseph max |diff| %.1f eps >= %d" % (worst[3], STRIP_LIMIT)
    return "%d problems vs ASTRA: max |diff| strip %.1f, joseph %.1f eps (< %d); line %.1f eps (reported)" % (
        n, worst[0], worst[3], STRIP_LIMIT, worst[1])


if __name__ == "__main__":
    script_main("astra", run)
