"""cellsplit: split voxels / pixels over bins in exact integer arithmetic.

2D parallel-beam projection (forward y = A x, back x = A^T y) on the CPU or on
a CUDA GPU, with identical results, and 1D powder integration matrices.

    import numpy as np, cellsplit
    plan = cellsplit.grid_plan((256, 256), theta, ndet=256)
    y = plan.forward(x)                     # int32 in, int64 out, CPU
    y = plan.forward(x, backend="cuda")     # the same numbers from the GPU

Integers only: y is the exact sum of x times weights in units of 2^-W. For
float data choose a scale: see quantize() and Plan.to_float().
"""
from ._native import (CellsplitError, ERR_ARG, ERR_DEVICE, ERR_RANGE, ERR_SPACE, ERR_UNSUPPORTED,
                      cpu_isa, cuda_available, cuda_status)
from ._powder import PowderPlan, powder_plan
from ._tomo2d import KINDS, Plan, frames_plan, grid_plan, quantize

version = "0.1.0"
__version__ = version

__all__ = ["grid_plan", "frames_plan", "Plan", "KINDS", "quantize", "powder_plan", "PowderPlan",
           "cpu_isa", "cuda_available", "cuda_status", "CellsplitError",
           "ERR_ARG", "ERR_SPACE", "ERR_RANGE", "ERR_UNSUPPORTED", "ERR_DEVICE"]
