# Getting Hardware Ray Tracing Working on RDNA3 (gfx1101)

This documents the non-obvious details required to use `IMAGE_BVH_INTERSECT_RAY`
on an RX 7800XT via HIP. The ISA reference alone is not sufficient — the correct
binary layout must be reverse-engineered from RADV (Mesa's Vulkan driver).

---

## The intrinsic

```cpp
hw_v4u r = __builtin_amdgcn_image_bvh_intersect_ray(
    node_ptr, tmax, origin, dir, inv_dir, desc
);
```

Vectors must be GCC `__vector_size__` types, not HIP's `float4`/`uint4`:

```cpp
typedef float        hw_v4f __attribute__((__vector_size__(16)));
typedef unsigned int hw_v4u __attribute__((__vector_size__(16)));
```

---

## Node type encoding

Bits 2:0 of every node pointer encode the node type. GFX11 values (matching RADV):

| Type        | Value | Size     |
|-------------|-------|----------|
| `TRIANGLE`  | `0`   | 64 bytes |
| `BOX32`     | `5`   | 128 bytes|
| `INVALID`   | `0xffffffff` | — |

Node pointer encoding:
```
ptr = (byte_offset >> 3) | type
```
`byte_offset` must be a multiple of 64 so the type bits don't overlap.

The ISA reference implies different values — use the RADV values (`radv_bvh_node_triangle = 0`,
`radv_bvh_node_box32 = 5`).

---

## Box node layout — 128 bytes, 128-byte aligned

Matches `radv_bvh_box32_node`:

```
bytes   0–15   child[4]          uint32  — child node pointers
bytes  16–111  bbox[4][2][3]     float   — [child][0=min,1=max][xyz]
byte  112      flags             uint32
bytes 116–127  pad[3]            uint32
```

Children come **first**, AABBs come **after**. Getting this order wrong produces
incorrect traversal silently — the hardware will test the wrong boxes.

---

## Triangle node layout — 64 bytes, 64-byte aligned

Matches `radv_bvh_triangle_node`:

```
bytes  0–35   coords[3][3]           float   — v0, v1, v2
bytes 36–47   reserved[3]            uint32  — zeros
byte  48      triangle_id            uint32  — returned as DW2 on hit ← critical
byte  52      geometry_id_and_flags  uint32  — set to 0
byte  56      reserved2              uint32  — zero
byte  60      id                     uint32  — mirror of triangle_id
```

**The hardware reads `triangle_id` from byte 48 and returns it as DW2.**
Placing the triangle index at byte 36 (the first reserved field) produces
`r2 = 0` on every hit, making all triangles appear as triangle 0.

---

## Return values

**Box node hit** — 4 child pointers sorted closest-first:
```
r0 = closest child ptr
r1 = second child ptr
r2 = third child ptr
r3 = farthest child ptr   (HW_NODE_INVALID if slot unused)
```

**Triangle node hit** — triangle-return mode 0:
```
r0 = t_num    (float bits)
r1 = t_denom  (float bits)
r2 = triangle_id  (from byte 48 of the triangle node)
r3 = hit_status   (non-zero = hit)
```

Hit distance: `t = __uint_as_float(r0) / __uint_as_float(r1)`

---

## BVH resource descriptor (T#)

Four DWORDs passed as `sgpr_r[4]`:

```
DW0 [31:0]   = gpu_base_addr[39:8]   (256-byte page number, low 32 bits)
DW1 [7:0]    = gpu_base_addr[47:40]  (page number, high 8 bits)
DW1 [31]     = box_sorting_enable    (set to 1 for closest-first ordering)
DW2 [31:0]   = size_field[31:0]
DW3 [9:0]    = size_field[41:32]
DW3 [31:28]  = type = 0x8            (required by spec)
```

**Size field** = number of 8-byte units in the BVH buffer minus 1:
```cpp
uint64_t size_field = (bvh_buffer_bytes / 8) - 1;
```

Using the node *count* instead of the buffer size causes the hardware to
reject all triangle hits whose node pointer exceeds the size field — producing
a black image with no hits.

The BVH buffer base address must be **256-byte aligned**.

---

## Verification checklist

1. Compile with `-S` and confirm `image_bvh_intersect_ray` appears in the ISA.
2. Print root box node on the CPU — verify child pointers have type bits `5`
   (BOX32) or `0` (triangle leaf), and that AABBs cover the expected scene bounds.
3. Add a GPU `printf` for the center pixel on frame 0 — verify `has_hit=1`,
   `t` matches expected geometry distance, and `normal` matches expected surface.
4. Normal-visualisation pass (output `n * 0.5 + 0.5`, red for miss) is the
   fastest way to distinguish "no hits" from "wrong triangle index" — the latter
   produces coherent but incorrect colours rather than solid red.
