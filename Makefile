CC ?= gcc
CFLAGS = -O2 -std=c99 -fPIC -Wall -Wextra -Iinclude

.PHONY: scalar clean
scalar: build/libcellsplit_scalar.so

build/libcellsplit_scalar.so: src/scalar/tomo2d.c include/cellsplit/tomo2d.h
	mkdir -p build
	$(CC) $(CFLAGS) -shared -o $@ src/scalar/tomo2d.c -lm

clean:
	rm -rf build
