#!/usr/bin/env python
"""Regenerate src/python/*_wrapper.c and c2py.h from the C2PY_BEGIN block of
src/python/glue.c.

Developer tool: run by hand after changing the spec. The output is committed,
so building or installing cellsplit does not need c2py23. Needs c2py23 (pip, or
PYTHONPATH pointing at a checkout). One spec gives two modules: _cellsplit_cpu
with every function, _cellsplit_cuda without the powder_* ones."""
from __future__ import print_function

import copy
import io
import os
import shutil

import c2py23
from c2py23.generator import generate
from c2py23.harvester import extract_from_file
from c2py23.parser import from_c2py_dict

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "src", "python")


def main():
    glue = os.path.join(SRC, "glue.c")
    spec = extract_from_file(glue)
    for module in ("_cellsplit_cpu", "_cellsplit_cuda"):
        s = copy.deepcopy(spec)
        s["module"] = module
        if module == "_cellsplit_cuda":
            s["functions"] = [f for f in s["functions"] if not f["py_sig"].startswith("powder_")]
        code = generate(from_c2py_dict(s, glue), use_single_header=True)
        path = os.path.join(SRC, module[1:] + "_wrapper.c")
        with io.open(path, "w", newline="\n") as f:
            f.write(u"" + code)
        print("wrote %s (c2py23 %s)" % (path, c2py23.__version__))
    shutil.copy(os.path.join(os.path.dirname(c2py23.__file__), "runtime", "c2py.h"), SRC)


if __name__ == "__main__":
    main()
