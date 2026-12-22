#!/usr/bin/env python
"""Build the native parts of cellsplit (Python 2.7 / 3, no setuptools).

  python tools/build_extension.py [--cuda auto|yes|no] [--out cellsplit] [--build build]

From one set of object files:
  <build>/libcellsplit.so        C library, CPU (run-time choice of AVX-512 / AVX2 / portable)
  <out>/_cellsplit_cpu.c2py23-<platform>.so     the same as a Python module (any Python >= 2.7)
and, with nvcc:
  <build>/libcellsplit_cuda.so   C library, forward / back on the GPU
  <out>/_cellsplit_cuda.c2py23-<platform>.so
The CUDA runtime is linked statically: the GPU module only needs the driver.

--cuda auto (default, or $CELLSPLIT_CUDA) builds the GPU part if nvcc is on the
PATH and says so if not; yes fails without it.
CC: C compiler (gcc). CELLSPLIT_CUDA_ARCH: GPU architectures, default below.
"""
from __future__ import print_function

import argparse
import os
import platform
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "cellsplit"))
from c2py_loader import _platform_key  # noqa: E402

CFLAGS = ["-std=c99", "-fPIC", "-Wall", "-Wextra", "-fvisibility=default"]
AVX2 = ["-O3", "-mavx2", "-mfma", "-fopenmp"]
AVX512 = ["-O3", "-mavx512f", "-mavx512bw", "-mavx512vl", "-mavx512dq", "-mavx512vnni", "-fopenmp"]
# native code for each, and PTX of the last one for anything newer
CUDA_ARCH = "60,70,75,80,86,89,90"


def which(name):
    for d in os.environ.get("PATH", "").split(os.pathsep):
        p = os.path.join(d, name)
        if os.path.isfile(p) and os.access(p, os.X_OK):
            return p
    return None


def run_all(cmds):
    """Run the commands at the same time; stop on the first that failed."""
    procs = []
    for c in cmds:
        print(" ".join(c))
        sys.stdout.flush()
        procs.append((c, subprocess.Popen(c, cwd=REPO)))
    bad = [c for c, p in procs if p.wait() != 0]
    if bad:
        sys.exit("failed: " + "\n        ".join(" ".join(c) for c in bad))


def version_script(path, names):
    with open(path, "w") as f:
        f.write("{ global: %s local: *; };\n" % " ".join(n + ";" for n in names))
    return "--version-script=" + path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cuda", choices=("auto", "yes", "no"), default=os.environ.get("CELLSPLIT_CUDA", "auto"))
    ap.add_argument("--out", default=os.path.join(REPO, "cellsplit"))
    ap.add_argument("--build", default=os.path.join(REPO, "build"))
    a = ap.parse_args()
    cc = os.environ.get("CC") or "gcc"
    out, build = os.path.abspath(a.out), os.path.abspath(a.build)
    obj = os.path.join(build, "obj")
    for d in (out, obj):
        if not os.path.isdir(d):
            os.makedirs(d)
    nvcc = which("nvcc")
    cuda = a.cuda == "yes" or (a.cuda == "auto" and nvcc is not None)
    if a.cuda == "yes" and nvcc is None:
        sys.exit("--cuda yes: nvcc is not on the PATH")
    x86 = platform.machine() in ("x86_64", "AMD64")

    def cobj(name, src, flags):
        o = os.path.join(obj, name + ".o")
        return o, [cc] + CFLAGS + ["-I" + os.path.join(REPO, "include")] + flags + ["-c", src, "-o", o]

    def isa(name, flags):
        return cobj(name, "src/%s/tomo2d.c" % name,
                    flags + ["-DCS_ISA_PREFIX=cs_%s_" % name, "-include", os.path.join(REPO, "src/cpu/isa_names.h")])

    cpu = [cobj("dispatch", "src/cpu/dispatch.c", ["-O2"] + (["-DCS_HAVE_X86"] if x86 else [])),
           cobj("powder1d", "src/powder/powder1d.c", ["-O2", "-fopenmp"])]
    if x86:
        cpu += [isa("avx2", AVX2), isa("avx512", AVX512)]
    pycpu = [cobj("glue_cpu", "src/python/glue.c", ["-O2"]),
             cobj("wrap_cpu", "src/python/cellsplit_cpu_wrapper.c", ["-O2", "-std=gnu99", "-w"])]
    gpu, pygpu = [], []
    if cuda:
        archs = os.environ.get("CELLSPLIT_CUDA_ARCH", CUDA_ARCH).split(",")
        gen = []
        for s in archs:
            gen += ["-gencode", "arch=compute_%s,code=sm_%s" % (s, s)]
        gen += ["-gencode", "arch=compute_%s,code=compute_%s" % (archs[-1], archs[-1])]
        o = os.path.join(obj, "cuda.o")
        gpu = [cobj("cuda_plan", "src/cuda/plan_cpu.c",
                    ["-O2", "-Dcs_tomo2d_forward=cs_cpu_forward", "-Dcs_tomo2d_back=cs_cpu_back"]),
               (o, [nvcc, "-O3", "--threads", str(min(len(archs) + 1, 8))] + gen +
                ["-Iinclude", "-Xcompiler", "-fPIC", "-c", "src/cuda/tomo2d.cu", "-o", o])]
        pygpu = [cobj("glue_cuda", "src/python/glue.c", ["-O2", "-DCS_NO_POWDER"]),
                 cobj("wrap_cuda", "src/python/cellsplit_cuda_wrapper.c", ["-O2", "-std=gnu99", "-w"])]
    run_all([c for _, c in cpu + pycpu + gpu + pygpu])

    def objs(*groups):
        return [o for g in groups for o, _ in g]

    def init(mod):
        return version_script(os.path.join(obj, mod + ".map"), ["PyInit_" + mod, "init" + mod])

    def so(mod):
        return os.path.join(out, "%s.c2py23-%s.so" % (mod, _platform_key()))

    capi = version_script(os.path.join(obj, "capi.map"), ["cs_tomo2d_*", "cs_powder1d_*", "cs_version", "cs_isa",
                                                          "cs_cuda_last_*"])
    tail = ["-lm", "-ldl"]
    links = [[cc, "-shared", "-fopenmp", "-static-libgcc", "-Wl," + capi, "-o",
              os.path.join(build, "libcellsplit.so")] + objs(cpu) + tail,
             [cc, "-shared", "-fopenmp", "-static-libgcc", "-Wl," + init("_cellsplit_cpu"), "-o",
              so("_cellsplit_cpu")] + objs(cpu, pycpu) + tail]
    if cuda:
        nl = [nvcc, "-shared", "-Xcompiler", "-static-libgcc", "-Xcompiler", "-static-libstdc++", "-Xlinker"]
        links += [nl + [capi, "-o", os.path.join(build, "libcellsplit_cuda.so")] + objs(gpu) + tail,
                  nl + [init("_cellsplit_cuda"), "-o", so("_cellsplit_cuda")] + objs(gpu, pygpu) + tail]
    run_all(links)
    if not cuda:
        print("cellsplit: CUDA module NOT built (%s)" % ("--cuda no" if a.cuda == "no" else "nvcc is not on the PATH"))


if __name__ == "__main__":
    main()
