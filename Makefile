HIPCC       = hipcc
ARCH        = --offload-arch=gfx1101
CFLAGS      = -march=native -std=c++17 -WCL4 -Werror -Wno-unused-function
CFLAGS_REL  = $(CFLAGS) $(ARCH) -O2
CFLAGS_DBG  = $(CFLAGS) $(ARCH) -Og
SDL_FLAGS   = $(shell pkg-config --cflags --libs sdl3)
OIDN_FLAGS  = -I/usr/local/include -L/usr/local/lib64 -Wl,-rpath,/usr/local/lib64 -lOpenImageDenoise

all: pathtracer pathtracer-dbg

pathtracer: src/main.cpp
	$(HIPCC) $(CFLAGS_REL) -x hip -o $@ $< $(SDL_FLAGS) $(OIDN_FLAGS)

pathtracer-dbg: src/main.cpp
	$(HIPCC) $(CFLAGS_DBG) -x hip -o $@ $< $(SDL_FLAGS) $(OIDN_FLAGS)

# ISA inspection
%.s: %.hip
	$(HIPCC) $(CFLAGS_REL) -S -o $@ $<

clean:
	rm -f pathtracer pathtracer-dbg src/*.s src/kernels/*.s

.PHONY: all clean pathtracer pathtracer-dbg
