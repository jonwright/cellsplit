CC ?= gcc
CFLAGS = -O2 -std=c99 -fPIC -Wall -Wextra -Iinclude
VARIANTS = scalar scalar_inc scalar_bf

.PHONY: all check clean $(VARIANTS)
all: $(VARIANTS)
scalar: build/libcellsplit_scalar.so
scalar_inc: build/libcellsplit_scalar_inc.so
scalar_bf: build/libcellsplit_scalar_bf.so

# scalar_bf is written for -O3 auto-vectorisation (see TUNING.md)
build/libcellsplit_scalar_bf.so: CFLAGS := $(subst -O2,-O3,$(CFLAGS))

build/libcellsplit_%.so: src/%/tomo2d.c include/cellsplit/tomo2d.h
	mkdir -p build
	$(CC) $(CFLAGS) -shared -o $@ $< -lm

check: all
	for v in $(VARIANTS); do CELLSPLIT_BACKEND=c:build/libcellsplit_$$v.so python3 tests/run_gates.py || exit 1; done

clean:
	rm -rf build
