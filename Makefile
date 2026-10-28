CC ?= gcc
CFLAGS = -O2 -std=c99 -fPIC -Wall -Wextra -Iinclude
VARIANTS = scalar scalar_inc scalar_bf simd avx512 avx2

.PHONY: all check check-cuda clean cuda $(VARIANTS)
all: $(VARIANTS)
scalar: build/libcellsplit_scalar.so
scalar_inc: build/libcellsplit_scalar_inc.so
scalar_bf: build/libcellsplit_scalar_bf.so
simd: build/libcellsplit_simd.so
avx512: build/libcellsplit_avx512.so
avx2: build/libcellsplit_avx2.so

# scalar_bf is written for -O3 auto-vectorisation (see TUNING.md)
build/libcellsplit_scalar_bf.so: CFLAGS := $(subst -O2,-O3,$(CFLAGS))

# avx512: intrinsics, OpenMP; includes src/scalar_inc/tomo2d.c as the plan code and the fallback
build/libcellsplit_avx512.so: CFLAGS := $(subst -O2,-O3,$(CFLAGS)) -mavx512f -mavx512bw -mavx512vl -mavx512dq -mavx512vnni -fopenmp
build/libcellsplit_avx512.so: src/scalar_inc/tomo2d.c

# avx2: the same design with 8 lanes, no AVX-512
build/libcellsplit_avx2.so: CFLAGS := $(subst -O2,-O3,$(CFLAGS)) -mavx2 -mfma -fopenmp
build/libcellsplit_avx2.so: src/scalar_inc/tomo2d.c

# simd: per-ISA kernels from src/simd/kern.h, target pragmas, -O3 for the scalar parts
build/libcellsplit_simd.so: CFLAGS := $(subst -O2,-O3,$(CFLAGS))
build/libcellsplit_simd.so: $(wildcard src/simd/*.h)

build/libcellsplit_%.so: src/%/tomo2d.c include/cellsplit/tomo2d.h
	mkdir -p build
	$(CC) $(CFLAGS) -shared -o $@ $< -lm

# spmv: stored sparse products (not in VARIANTS)
.PHONY: spmv
spmv: build/libcellsplit_spmv.so
build/libcellsplit_spmv.so: src/spmv/spmv.c
	mkdir -p build
	$(CC) -O3 -march=native -fopenmp -std=c99 -fPIC -Wall -Wextra -shared -o $@ $<

# cuda: not in VARIANTS. CPU code of scalar_inc for the plan / sparse calls, CUDA forward / back.
cuda: build/libcellsplit_cuda.so
build/cuda_cpu.o: src/cuda/plan_cpu.c src/scalar_inc/tomo2d.c include/cellsplit/tomo2d.h
	mkdir -p build
	$(CC) $(CFLAGS) -Dcs_tomo2d_forward=cs_cpu_forward -Dcs_tomo2d_back=cs_cpu_back -c -o $@ src/cuda/plan_cpu.c
build/libcellsplit_cuda.so: src/cuda/tomo2d.cu build/cuda_cpu.o include/cellsplit/tomo2d.h
	nvcc -O3 -arch=sm_89 -Iinclude -Xcompiler -fPIC -shared -o $@ $< build/cuda_cpu.o

check-cuda: cuda
	CELLSPLIT_BACKEND=c:build/libcellsplit_cuda.so python3 tests/run_gates.py

check: all
	for v in $(VARIANTS); do CELLSPLIT_BACKEND=c:build/libcellsplit_$$v.so python3 tests/run_gates.py || exit 1; done

clean:
	rm -rf build

# powder: 1D powder integration matrices (not a tomo2d variant; not in VARIANTS)
.PHONY: powder
powder: build/libcellsplit_powder.so
build/libcellsplit_powder.so: src/powder/powder1d.c include/cellsplit/powder1d.h
	mkdir -p build
	$(CC) $(CFLAGS) -fopenmp -shared -o $@ $< -lm

# powder_dot: powder matrix x uint16 frame, scalar run16 and packed AVX-512 (not in VARIANTS)
.PHONY: powder_dot
powder_dot: build/libcellsplit_powder_dot.so
build/libcellsplit_powder_dot.so: src/powder_dot/powder_dot.c
	mkdir -p build
	$(CC) -O3 -march=native -fopenmp -std=gnu99 -fPIC -Wall -Wextra -shared -o $@ $< -lm
