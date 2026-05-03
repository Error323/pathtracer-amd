# RDNA3 Path Tracer

A from-scratch GPU path tracer written to learn ray tracing **at the hardware
level** on AMD RDNA3 (gfx1101 / RX 7800XT) via HIP. The goal is to build up the
full pipeline — software BVH traversal, then hardware ray tracing intrinsics,
then a learned denoiser running on WMMA cores — without leaning on any vendor
ray-tracing SDK or framework.

The non-obvious details of getting `IMAGE_BVH_INTERSECT_RAY` working on RDNA3
(node layouts, descriptor format, intrinsic vector types) are documented
separately in [`amdraytracer.md`](amdraytracer.md).

## What's implemented

- **Software BVH** (`bvh.h`) and **hardware BVH** (`bvh_hw.h`) traversal — the
  hardware path uses `IMAGE_BVH_INTERSECT_RAY` with RADV-compatible 64/128-byte
  node layouts.
- **TLAS-style instancing**: a single mesh can be instanced N times with
  different transforms and material offsets (see `scene_dragons.h` — 17
  dragons sharing one BVH).
- **Path tracing kernel** with MIS direct lighting, area light sampling, and
  five BSDFs: diffuse, mirror, glass, plastic (dielectric coat), metal.
- **OpenImageDenoise** integration (HIP backend) with albedo + normal aux
  buffers for fast, clean previews.
- **Lanczos3 upscale** for fullscreen mode (renders at half resolution, scales
  to native).
- Multiple debug visualizations: BVH heatmap, overdraw, normals, depth,
  wireframe, checker.
- Single-translation-unit build — `src/main.cpp` `#include`s everything; one
  invocation of `hipcc`, no CMake.

## Build

Requires:
- ROCm / HIP (`hipcc` on `$PATH`)
- SDL3 (`pkg-config sdl3`)
- OpenImageDenoise built with HIP support, installed under `/usr/local`

```sh
make            # builds pathtracer (-O2) and pathtracer-dbg (-Og)
make pathtracer # release only
make clean
```

The `--offload-arch=gfx1101` in the Makefile targets RX 7700/7800-series. Edit
that line for other RDNA3 SKUs.

## Run

```sh
./pathtracer            # interactive viewer
./pathtracer --test     # run GPU unit tests and exit
```

The active scene is selected in `src/main.cpp` near line 142 — uncomment one of
the `build_scene_*` calls. Available scenes: `cornell`, `dragon`, `sponza`,
`sanmiguel`, `showcase`, `dragons`.

### Controls

| Key            | Action                                           |
|----------------|--------------------------------------------------|
| `WASD`         | Move (forward / left / back / right)             |
| `Space` / `Shift` | Move up / down                                |
| `Mouse`        | Look (click window to capture, `Esc` to release) |
| `Left Ctrl`    | Hold for 10× slower movement / look              |
| `R`            | Reset camera to scene default                    |
| `F`            | Toggle fullscreen (with Lanczos3 upscale)        |
| `F1`           | Toggle on-screen stats overlay                   |
| `F2`           | Toggle depth-of-field                            |
| `N`            | Toggle OIDN denoiser                             |
| `1`–`6`        | Debug modes (BVH / overdraw / normals / depth / wireframe / checker) |
| `P`            | Save current frame as `frame.ppm`                |
| `Esc`          | Release mouse, then quit                         |

## Layout

```
src/
  main.cpp              # entry point; #includes everything
  arena.h               # bump allocators (permanent + scratch)
  math.h                # vector / matrix helpers
  scene.h               # Scene/Mesh/Instance/Material/Camera types
  bvh.h, bvh_hw.h       # SW + HW BVH builders
  loader.h              # OBJ/MTL parser
  scene_*.h             # individual scene definitions
  kernels/              # all GPU kernels (.hip)
    pathtrace.hip       # main path tracing kernel
    traverse_sw.hip     # software BVH traversal
    traverse_hw.hip     # IMAGE_BVH_INTERSECT_RAY traversal
    debug.hip           # visualization kernels
    upscale.hip         # Lanczos3 upscale
    test.hip            # unit tests
models/                  # OBJ assets (untracked)
```

## License

MIT — see [`LICENSE`](LICENSE).
