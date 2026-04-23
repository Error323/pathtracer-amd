HIPCC     = hipcc
ARCH      = --offload-arch=gfx1101
CFLAGS    = -O2 -std=c++17 $(ARCH)
SDL_FLAGS = $(shell pkg-config --cflags --libs sdl3)

all: pathtracer

pathtracer: src/main.cpp
	$(HIPCC) $(CFLAGS) -x hip -o $@ $< $(SDL_FLAGS)

# ISA inspection
%.s: %.hip
	$(HIPCC) $(CFLAGS) -S -o $@ $<

clean:
	rm -f pathtracer src/*.s src/kernels/*.s

.PHONY: all clean pathtracer
