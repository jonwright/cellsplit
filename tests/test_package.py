"""The cellsplit Python package: shapes, input checks, errors, float scale, CPU == CUDA.
Runs as a script or under pytest, on Python 2.7 and 3. CUDA tests need a GPU and say SKIP without."""
from __future__ import print_function

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.environ.get("CELLSPLIT_PATH", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
import cellsplit  # noqa: E402

TH = np.linspace(0, math.pi, 40, endpoint=False)


def raises(exc, f, *a, **k):
    try:
        f(*a, **k)
    except exc as e:
        return e
    raise AssertionError("%s not raised" % exc.__name__)


def data(shape, seed=0, top=1000):
    return np.random.RandomState(seed).randint(-top, top, size=shape).astype(np.int32)


def test_shapes_and_transpose():
    for kind in sorted(cellsplit.KINDS):
        for p in (cellsplit.grid_plan((30, 41), TH, 50, kind=kind),
                  cellsplit.frames_plan((30, 41), TH, np.linspace(-9, 9, 40), kind=kind)):
            x, y = data(p.shape), data(p.data_shape, 1)
            f, b = p.forward(x), p.back(y)
            assert f.shape == p.data_shape and b.shape == p.shape and f.dtype == b.dtype == np.int64
            assert sum(int(i) * int(j) for i, j in zip(f.ravel(), y.ravel())) == \
                sum(int(i) * int(j) for i, j in zip(b.ravel(), x.ravel())), kind


def test_sparse_is_the_operator():
    p = cellsplit.grid_plan((12, 9), TH, 14)
    x = data(p.shape)
    ip, ix, d = p.csr()
    y = [int((d[a:b].astype(np.int64) * x.ravel()[ix[a:b]]).sum()) for a, b in zip(ip[:-1], ip[1:])]
    assert y == p.forward(x).ravel().tolist()
    assert len(d) == p.sizes()["nnz"] and len(p.csc()[2]) == len(d)


def test_masks():
    p = cellsplit.grid_plan((30, 41), TH, 50)
    x, vm = data(p.shape), np.zeros(p.shape, bool)
    vm[5:12, 20:30] = True
    dm = np.zeros(p.data_shape, bool)
    dm[::2] = True
    f = p.forward(x, vmask=vm, dmask=dm)
    assert np.array_equal(f, np.where(dm, p.forward(np.where(vm, x, 0)), 0)) and f.any()
    raises(ValueError, p.forward, x, vmask=vm[1:])


def test_inputs_are_checked():
    p = cellsplit.grid_plan((30, 41), TH, 50)
    raises(TypeError, p.forward, np.zeros(p.shape))
    raises(ValueError, p.forward, np.zeros((30, 40), np.int32))
    raises(ValueError, p.forward, np.full(p.shape, 2 ** 40, np.int64))
    x = data(p.shape)
    ref = p.forward(x)
    for a in (x.astype(np.int64), x.astype(np.int16), np.asfortranarray(x), np.repeat(x, 2, axis=1)[:, ::2]):
        assert np.array_equal(p.forward(a), ref)
    raises(ValueError, cellsplit.grid_plan, (30, 41), TH, 50, kind="cubic")
    raises(ValueError, cellsplit.grid_plan, (30, 41), [np.nan], 50)
    raises(ValueError, cellsplit.frames_plan, (30, 41), TH, TH[1:])
    raises(ValueError, p.forward, x, backend="opencl")
    e = raises(cellsplit.CellsplitError, cellsplit.grid_plan, (30, 41), TH, 50, W=50)
    assert e.code == cellsplit.ERR_ARG
    q = cellsplit.grid_plan((30, 41), TH, 50, W=30)
    x[3, 3] = q.bounds[0] + 1
    assert raises(cellsplit.CellsplitError, q.forward, x).code == cellsplit.ERR_RANGE


def test_native_buffers_are_checked():
    from cellsplit._native import native
    p, m, e = cellsplit.grid_plan((30, 41), TH, 50), native(), np.zeros(0, np.uint8)
    x, y = np.zeros(30 * 41, np.int32), np.zeros(2000, np.int64)
    assert m.forward(p.buf, x, e, e, y, 0) == 0
    for bad in ((p.buf[:-1], x, e, e, y), (p.buf, x[1:], e, e, y), (p.buf, x, e, e, y[1:]),
                (p.buf, x, np.ones(3, np.uint8), e, y), (np.zeros(5, np.int64), x, e, e, y),
                (np.zeros_like(p.buf), x, e, e, y)):
        assert m.forward(*(bad + (0,))) < 0
    raises((TypeError, ValueError), m.forward, p.buf, x.astype(np.float32), e, e, y, 0)


def test_float_scale():
    p = cellsplit.grid_plan((64, 64), TH, 80)
    a = np.random.RandomState(3).rand(64, 64)
    xi, s = cellsplit.quantize(a, p.bounds[0])
    assert np.abs(xi).max() <= p.bounds[0] < 2.01 * np.abs(xi).max()
    f = p.to_float(p.forward(xi), s)
    ip, ix, d = p.csr()
    want = [(d[i:j] / 2.0 ** p.W * a.ravel()[ix[i:j]]).sum() for i, j in zip(ip[:-1], ip[1:])]
    assert np.allclose(f.ravel(), want, atol=200 / s)
    assert cellsplit.quantize(np.zeros(3), 10)[1] == 1.0
    raises(ValueError, cellsplit.quantize, a, 10, scale=100.0)
    raises(ValueError, cellsplit.quantize, [np.nan], 10)


def test_isa_override():
    old = os.environ.get("CELLSPLIT_ISA")
    p = cellsplit.grid_plan((30, 41), TH, 50)
    x = data(p.shape)
    try:
        os.environ["CELLSPLIT_ISA"] = "scalar"
        assert cellsplit.cpu_isa() == "scalar"
        ref = p.forward(x)
        os.environ["CELLSPLIT_ISA"] = "sse9"
        assert raises(cellsplit.CellsplitError, p.forward, x).code == cellsplit.ERR_ARG
    finally:
        del os.environ["CELLSPLIT_ISA"]
        if old is not None:
            os.environ["CELLSPLIT_ISA"] = old
    assert np.array_equal(p.forward(x), ref)


def test_powder():
    n = 200
    rs = np.random.RandomState(5)
    x0 = rs.uniform(2, 90, n)
    co = np.zeros((n, 4, 2), np.float32)
    co[:, :, 0] = x0[:, None] + np.array([0, 0.9, 1.3, 0.4])
    co[:, :, 1] = np.array([0, 0.1, 1.0, 0.9])
    p = cellsplit.powder_plan(corners=co, dx=0.5, nbins=250, W=15)
    ip, ix, d = p.csc_int()
    assert (np.add.reduceat(d.astype(np.int64), ip[:-1].astype(int)) == 1 << 15).all() and not p.lost().any()
    assert p.csr()[2].sum() == d.sum() == p.csc_run16()[2].sum()
    q = cellsplit.powder_plan(centres=x0, dx=0.5, nbins=100)
    want = np.minimum(np.floor(x0.astype(np.float32) / 0.5), 100)
    assert np.array_equal(q.csc_nosplit(), want.astype(np.uint32))
    raises(ValueError, cellsplit.powder_plan)


def test_cuda_same_numbers():
    if not cellsplit.cuda_available():
        assert "CELLSPLIT_NEED_CUDA" not in os.environ, cellsplit.cuda_status()
        print("  SKIP cuda: " + cellsplit.cuda_status())
        return
    for kind in sorted(cellsplit.KINDS):
        p = cellsplit.grid_plan((130, 111), TH, 150, kind=kind)
        x, y = data(p.shape), data(p.data_shape, 1)
        assert np.array_equal(p.forward(x), p.forward(x, backend="cuda")), kind
        assert np.array_equal(p.back(y), p.back(y, backend="cuda")), kind


def main():
    print("cellsplit %s from %s, Python %s, cpu %s, cuda %s" % (
        cellsplit.version, os.path.dirname(cellsplit.__file__), sys.version.split()[0],
        cellsplit.cpu_isa(), cellsplit.cuda_status()))
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_")]
    for name, f in tests:
        f()
        print("  PASS " + name)
    print("package: PASS  %d tests" % len(tests))


if __name__ == "__main__":
    main()
