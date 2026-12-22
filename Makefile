# The shipped libraries and the Python modules: tools/build_extension.py
#   build/libcellsplit.so  build/libcellsplit_cuda.so  cellsplit/_cellsplit_{cpu,cuda}.c2py23-*.so
# make            build (CUDA if nvcc is on the PATH)
# make check      all gates: CPU at every instruction set, Python modules, CUDA, CPU == CUDA
# make check-cpu  the same without a GPU.   make -j6 runs the gates side by side.   FULL=--full: larger sizes
CC ?= gcc
PYTHON ?= python3
FULL ?=
CFLAGS = -O2 -std=c99 -fPIC -Wall -Wextra -Iinclude

.PHONY: all clean check check-cpu check-cuda check-cross check-package
all:
	CC=$(CC) $(PYTHON) tools/build_extension.py

# one gate run per instruction set this CPU has; the backend line names the code that ran
ISAS := scalar $(if $(shell grep -m1 -w avx2 /proc/cpuinfo 2>/dev/null),avx2) $(if $(shell grep -m1 -w avx512_vnni /proc/cpuinfo 2>/dev/null),avx512)
GATES_ISA = $(addprefix gates-,$(ISAS))
.PHONY: $(GATES_ISA) gates-py-cpu gates-cuda gates-py-cuda
$(GATES_ISA): gates-%: all
	CELLSPLIT_ISA=$* CELLSPLIT_BACKEND=c:build/libcellsplit.so $(PYTHON) tests/run_gates.py $(FULL)
gates-py-cpu: all
	CELLSPLIT_BACKEND=py:cpu $(PYTHON) tests/run_gates.py $(FULL)
gates-cuda: all
	CELLSPLIT_BACKEND=c:build/libcellsplit_cuda.so $(PYTHON) tests/run_gates.py $(FULL)
gates-py-cuda: all
	CELLSPLIT_BACKEND=py:cuda $(PYTHON) tests/run_gates.py $(FULL)
KINDS = strip line nearest joseph strip_fast
.PHONY: $(addprefix cross-,$(KINDS)) $(addprefix crosscpu-,$(KINDS))
$(addprefix cross-,$(KINDS)): cross-%: all
	$(PYTHON) tests/gate_cross.py --kind $* $(FULL)
$(addprefix crosscpu-,$(KINDS)): crosscpu-%: all
	$(PYTHON) tests/gate_cross.py --no-cuda --kind $* $(FULL)
check-cross: $(addprefix cross-,$(KINDS))
check-package: all
	$(PYTHON) tests/test_package.py

check-cpu: $(GATES_ISA) gates-py-cpu check-package $(addprefix crosscpu-,$(KINDS))
check-cuda: gates-cuda gates-py-cuda check-cross
check: $(GATES_ISA) gates-py-cpu check-package check-cuda

# single-variant libraries, for the benchmarks
.PHONY: variants
variants: build/libcellsplit_scalar_inc.so build/libcellsplit_avx2.so build/libcellsplit_avx512.so
build/libcellsplit_avx512.so: CFLAGS := $(subst -O2,-O3,$(CFLAGS)) -mavx512f -mavx512bw -mavx512vl -mavx512dq -mavx512vnni -fopenmp
build/libcellsplit_avx2.so: CFLAGS := $(subst -O2,-O3,$(CFLAGS)) -mavx2 -mfma -fopenmp
build/libcellsplit_%.so: src/%/tomo2d.c src/scalar_inc/tomo2d.c include/cellsplit/tomo2d.h
	mkdir -p build
	$(CC) $(CFLAGS) -shared -o $@ $< -lm

# spmv, powder_dot: stored matrix experiments (bench/)
.PHONY: spmv powder_dot
spmv: build/libcellsplit_spmv.so
build/libcellsplit_spmv.so: src/spmv/spmv.c
	mkdir -p build
	$(CC) -O3 -march=native -fopenmp -std=c99 -fPIC -Wall -Wextra -shared -o $@ $<
powder_dot: build/libcellsplit_powder_dot.so
build/libcellsplit_powder_dot.so: src/powder_dot/powder_dot.c
	mkdir -p build
	$(CC) -O3 -march=native -fopenmp -std=gnu99 -fPIC -Wall -Wextra -shared -o $@ $< -lm

clean:
	rm -rf build cellsplit/_cellsplit_*.so
