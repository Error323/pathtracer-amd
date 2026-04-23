HIPCC       = hipcc
ARCH        = --offload-arch=gfx1101
CFLAGS      = -std=c++17 $(ARCH)
CFLAGS_REL  = $(CFLAGS) -O2 -march=native
CFLAGS_DBG  = $(CFLAGS) -Og
SDL_FLAGS   = $(shell pkg-config --cflags --libs sdl3)

all: pathtracer pathtracer-dbg

pathtracer: src/main.cpp
	$(HIPCC) $(CFLAGS_REL) -x hip -o $@ $< $(SDL_FLAGS)

pathtracer-dbg: src/main.cpp
	$(HIPCC) $(CFLAGS_DBG) -x hip -o $@ $< $(SDL_FLAGS)

# ISA inspection
%.s: %.hip
	$(HIPCC) $(CFLAGS_REL) -S -o $@ $<

clean:
	rm -f pathtracer pathtracer-dbg src/*.s src/kernels/*.s

.PHONY: all clean pathtracer pathtracer-dbg
