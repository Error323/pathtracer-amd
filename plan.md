# HIP Path Tracer for RDNA3 (RX 7800XT)

## Context

Build a path tracer from scratch in HIP, targeting the AMD RX 7800XT (gfx1101, RDNA3). The goal is learning — understanding GPU ray tracing from the algorithm level down to the hardware, using HIP with intrinsics as the deepest practical abstraction layer. The renderer should exercise all three major functional units: RA (ray tracing), VALU (shading), and WMMA (denoising).

**Target device:**
- 30 WGPs / 60 CUs, 2124 MHz, 16 GB VRAM, 624 GB/s bandwidth
- 4 MB L2 cache, gfx1101 architecture
- HW ray tracing via `IMAGE_BVH_INTERSECT_RAY` (chapter 10.9 of RDNA3 ISA ref)
- WMMA matrix units for FP16 matrix multiply

**Display:** SDL2 window with `hipMemcpy` to host framebuffer.

---

## Phase 1 — Scaffolding & Software Ray Tracing

Build a working path tracer using pure compute (no HW RT yet). This establishes the foundation and gives a performance baseline to compare against HW acceleration later.

### 1.1 Project setup
- **Files:** `Makefile`, `src/main.cpp`, `src/kernels/` for `.hip` files
- **Dependencies:** HIP (ROCm), SDL2
- **Build:** Makefile with `hipcc`, single translation unit builds, target `--offload-arch=gfx1101`
- SDL2 window creation, event loop, framebuffer display
- Basic camera struct (origin, direction, FOV), keyboard/mouse controls

### 1.2 Scene representation
- Triangle mesh storage: vertex buffer, index buffer (device memory)
- Simple hardcoded scene to start (Cornell box)
- Later: OBJ loader for arbitrary meshes
- Material struct: albedo, emission, roughness, type (diffuse/mirror/glass)

### 1.3 Software BVH builder (GPU compute)
All in HIP kernels, following the LBVH algorithm:
1. **AABB kernel** — compute bounding box per triangle (1 thread per triangle)
2. **Morton code kernel** — compute 30-bit Morton code per triangle from centroid position
3. **Radix sort kernel** — GPU parallel radix sort of Morton codes (multiple passes)
4. **Tree build kernel** — Karras (2012) algorithm: build binary tree from sorted Morton codes, then collapse to BVH4 (4-wide nodes matching HW expectations)
5. **Refit kernel** — bottom-up pass to compute tight AABBs for internal nodes

BVH4 node layout in device memory (128 bytes per node, 256-byte aligned):
```
struct BVH4Node {
    float4 child_aabb[4];    // min_x, min_y, min_z, max_x per child (64 bytes)
    float4 child_aabb_hi[4]; // max_y, max_z, padding per child (64 bytes)
    uint32_t children[4];    // child pointers (type encoded in bits)
};
```

### 1.4 Software BVH traversal kernel
- Stack-based traversal in LDS (per-thread stack, ~32 entries)
- Ray-box intersection: slab method (min/max of t-intervals per axis)
- Ray-triangle intersection: Moller-Trumbore
- Front-to-back ordering of box children (manual sort by t_min)
- Closest-hit tracking across entire BVH

### 1.5 Path tracing kernel
- Ray generation from camera (1 thread per pixel)
- Iterative bouncing loop (max ~8 bounces)
- Russian roulette termination
- Cosine-weighted hemisphere sampling for diffuse
- Perfect reflection/refraction for mirror/glass
- Accumulation buffer (progressive rendering: average over frames)

### 1.6 Tone mapping & display
- Simple kernel: accumulation buffer (float4) -> RGBA8 framebuffer
- Reinhard or ACES tone mapping
- Gamma correction (linear -> sRGB)
- `hipMemcpy` to host, `SDL_UpdateTexture` to display

**Milestone:** Cornell box rendering at interactive rates, purely on VALU. Profile with `rocprof` to measure rays/second baseline.

---

## Phase 2 — Hardware Ray Tracing (RA Unit)

Replace the software traversal with RDNA3's fixed-function ray accelerator using HIP intrinsics.

### 2.1 BVH format for hardware RA
Restructure BVH node layout to match what `IMAGE_BVH_INTERSECT_RAY` expects (ISA doc Table 54):
- 256-byte aligned nodes
- BVH Resource Descriptor (128-bit): base address, size, pointer flags, box sorting, triangle return mode
- Node pointer encoding for box vs triangle nodes
- Reference RADV source for exact binary layout

### 2.2 Hardware traversal kernel
Replace software traversal with intrinsics:
```cpp
// BVH intersection — dispatches to RA unit
__builtin_amdgcn_image_bvh_intersect_ray(
    node_pointer, ray_extent, ray_origin, ray_dir, ray_inv_dir, resource_descriptor
);

// BVH stack management in LDS
__builtin_amdgcn_ds_bvh_stack_rtn(
    stack_addr, last_visited_addr, data
);
```

- Traversal loop: issue intersection, wait on vmcnt, check result type
- Box hit: push children to LDS stack via `ds_bvh_stack_rtn`
- Triangle hit: record intersection, continue or terminate
- Stack exhaustion: switch to stackless mode (parent lookup)

### 2.3 Benchmark comparison
- Compare rays/second: software traversal (Phase 1) vs HW RA (Phase 2)
- Profile with RGP (Radeon GPU Profiler): verify `IMAGE_BVH_INTERSECT_RAY` in ISA disassembly
- Measure VALU occupancy improvement (RA frees ALU for other work)

**Milestone:** Same Cornell box scene, now using HW RT. Expect 2-4x traversal speedup.

---

## Phase 3 — WMMA Denoiser

Add a neural denoiser using the WMMA matrix units so the path tracer can run at 1 spp and still look clean.

### 3.1 Approach decision
Two options:
- **Option A:** Integrate OIDN 2.x (HIP backend) — fast to get running, proven quality
- **Option B:** Write a minimal U-Net from scratch using WMMA intrinsics — deeper learning

Recommend: **Start with Option A** to get a quality baseline, then attempt **Option B** for a simplified network.

### 3.2 OIDN integration (Option A)
- Build OIDN with HIP support
- Path tracer outputs: noisy color, albedo, normals (3 render targets)
- Feed to OIDN filter, output denoised image
- Measure denoiser time separately

### 3.3 Custom WMMA denoiser (Option B)
Write a minimal U-Net in HIP using WMMA intrinsics:
```cpp
__builtin_amdgcn_wmma_f16_16x16x16_f16(A, B, C)  // C += A * B
__builtin_amdgcn_wmma_f32_16x16x16_f16(A, B, C)  // FP32 accumulation
```
- 3-4 encoder stages, bottleneck, 3-4 decoder stages
- Skip connections
- Use OIDN's pretrained weights (open, Apache 2.0), load from `.tza` files
- Inference only on GPU — all conv layers as WMMA matmuls

### 3.4 Auxiliary buffers
The path tracing kernel (Phase 1.5) needs to also output:
- **Albedo buffer** — material color at first hit (no lighting)
- **Normal buffer** — world-space normal at first hit
- **Depth buffer** — distance to first hit (optional, helps denoiser)

These are cheap — just save values from the first bounce.

**Milestone:** 1 spp path tracing + denoise looks comparable to 64+ spp. All three functional units active.

---

## Phase 4 — Profiling & Optimization

### 4.1 ISA inspection
```bash
hipcc --offload-arch=gfx1101 -S src/kernels/traverse.hip -o traverse.s
```
- Verify expected instructions appear (IMAGE_BVH, DS_BVH_STACK, WMMA)
- Check VGPR usage per kernel (affects occupancy)
- Look for unnecessary spills to scratch memory

### 4.2 RGP profiling
- Identify per-kernel timing breakdown
- Check RA unit utilization
- Check WMMA utilization
- Memory bandwidth utilization vs 624 GB/s peak

### 4.3 Optimization targets
- **Occupancy:** Tune VGPR usage to maximize waves per CU (aim for 8+ waves)
- **Memory:** Coalesce global memory accesses, use LDS for shared data within workgroups
- **Divergence:** Minimize branch divergence within waves (ray coherence sorting)
- **Overlap:** Pipeline RA work with VALU shading across frames or tiles

---

## File Structure

```
raytracing-amd/
├── Makefile
├── plan.md
├── docs/
│   └── rdna3-shader-instruction-set-architecture-feb-2023_0.pdf
├── src/
│   ├── main.cpp                  # SDL2 window, event loop, launch kernels
│   ├── camera.h                  # Camera struct, ray generation math
│   ├── scene.h                   # Scene description, materials
│   ├── bvh.h                     # BVH node structs, resource descriptor
│   ├── kernels/
│   │   ├── bvh_build.hip         # LBVH construction kernels
│   │   ├── traverse_sw.hip       # Software BVH traversal (Phase 1)
│   │   ├── traverse_hw.hip       # HW RA traversal with intrinsics (Phase 2)
│   │   ├── pathtrace.hip         # Path tracing loop, shading, materials
│   │   ├── tonemap.hip           # Tone mapping + gamma correction
│   │   └── denoise.hip           # WMMA denoiser kernels (Phase 3)
│   └── utils/
│       ├── obj_loader.cpp        # OBJ mesh loading
│       └── profiler.h            # Timing utilities
├── models/                       # Test meshes (OBJ files)
└── weights/                      # Denoiser weights (Phase 3)
```

---

## Verification

After each phase:

1. **Visual correctness** — Compare renders against a reference renderer (e.g. Blender Cycles with same scene/materials)
2. **Performance** — `rocprof` kernel timing, rays/second metric
3. **ISA verification** — Compile with `-S`, confirm target instructions are emitted
4. **RGP profiling** — Confirm RA/WMMA units are active, identify bottlenecks

---

## Build System

Simple Makefile with single translation unit builds — each `.hip`/`.cpp` file compiles independently:

```makefile
HIPCC     = hipcc
ARCH      = --offload-arch=gfx1101
CFLAGS    = -O2 -std=c++17 $(ARCH)
SDL_FLAGS = $(shell sdl2-config --cflags --libs)

all: pathtracer

pathtracer: src/main.cpp
	$(HIPCC) $(CFLAGS) -o $@ $< $(SDL_FLAGS)

# ISA inspection
%.s: %.hip
	$(HIPCC) $(CFLAGS) -S -o $@ $<
```

## Dependencies

- ROCm + HIP (6.x+) for gfx1101 support
- SDL2 for display
- OIDN 2.x with HIP backend (Phase 3A)
- RGP (Radeon GPU Profiler) for profiling
