// ─── Node pointer encoding ──────────────────────────────────────────────────
// bits 2:0  = node type
// bits 31:3 = (byte_offset_from_base >> 3)
// byte_offset must be a multiple of 64 so type bits don't overlap.

static constexpr u32 HW_NODE_BOX32 = 5u;     // float32 AABB node (128 bytes) — matches radv_bvh_node_box32
static constexpr u32 HW_NODE_TRIANGLE = 0u;  // triangle node      (64 bytes) — matches radv_bvh_node_triangle
static constexpr u32 HW_NODE_INVALID = 0xffffffffu;

static inline u32
hw_ptr(u32 byte_off, u32 type) {
    // byte_off must be 64-byte aligned so (byte_off>>3) has bits 2:0 == 0
    return (byte_off >> 3u) | type;
}

// ─── Float32 Box Node — 128 bytes, 128-byte aligned ─────────────────────────
// Layout confirmed from AMD gpurt (BuildQBVH.hlsl) and Mesa RADV:
//   - child pointers FIRST at bytes 0-15
//   - then AoS per-child AABB: [child][0=min/1=max][xyz] at bytes 16-111
//   - flags/pad at bytes 112-127
struct HWBoxNode {
    u32 child[4];    // bytes   0-15  — child node pointers
    f32 bbox[4][2][3];  // bytes  16-111 — [child][0=min,1=max][xyz]
    u32 flags;       // byte  112     — reserved
    u32 pad[3];      // bytes 116-127 — reserved
};
static_assert(sizeof(HWBoxNode) == 128, "");

// ─── Triangle Node — 64 bytes, 64-byte aligned ──────────────────────────────
// RADV layout (radv_bvh_triangle_node):
//   coords[3][3]         bytes  0-35  (v0,v1,v2)
//   reserved[3]          bytes 36-47  (zeros)
//   triangle_id          byte  48     — returned as DW2 by IMAGE_BVH_INTERSECT_RAY
//   geometry_id_and_flags byte 52     — set to 0
//   reserved2            byte  56
//   id                   byte  60     — secondary ID slot, also set to tri_id
struct HWTriNode {
    f32 v0[3];         // byte  0  (12 bytes)
    f32 v1[3];         // byte 12  (12 bytes)
    f32 v2[3];         // byte 24  (12 bytes)
    u32 reserved0;  // byte 36  — was tri_id; hardware does NOT read this for DW2
    u32 geom_id;    // byte 40  — geometry_id_and_flags, set to 0
    u32 reserved1;  // byte 44
    u32 tri_id;     // byte 48  — triangle_id: returned as DW2 on hit
    u32 reserved2;  // byte 52
    u32 reserved3;  // byte 56
    u32 id;         // byte 60  — secondary tri_id copy (RADV 'id' field)
};
static_assert(sizeof(HWTriNode) == 64, "");

// ─── CPU BVH4 builder (collapsed from binary BVH) ──────────────────────────
//
// The hardware tests 4 child AABBs per box node in parallel and sorts by
// distance.  A naive binary→HW conversion wastes 2 of 4 slots.  BVH4
// collapse pulls grandchildren up: if a binary child is internal, replace
// it with its two children — yielding 3 or 4 effective children per node.

// Gather up to 4 effective children by collapsing one level.
// Returns the number of children (2–4).
static int
gather_children(const BVHNode* sw, int sw_idx, int out[4]) {
    const BVHNode& node = sw[sw_idx];
    int n = 0;
    // Left branch
    if (sw[node.left].tri_idx < 0) {  // internal → collapse
        out[n++] = sw[node.left].left;
        out[n++] = sw[node.left].right;
    } else {
        out[n++] = node.left;
    }
    // Right branch
    if (sw[node.right].tri_idx < 0) {  // internal → collapse
        out[n++] = sw[node.right].left;
        out[n++] = sw[node.right].right;
    } else {
        out[n++] = node.right;
    }
    return n;
}

// Count BVH4 box and triangle nodes (uses same collapse logic as builder).
static void
count_hw_nodes(const BVHNode* sw, int idx, int& n_internal, int& n_leaf) {
    if (sw[idx].tri_idx >= 0) {
        n_leaf++;
        return;
    }
    n_internal++;
    int children[4];
    int nc = gather_children(sw, idx, children);
    for (int i = 0; i < nc; i++) count_hw_nodes(sw, children[i], n_internal, n_leaf);
}

// Recursive builder — returns the hardware node pointer for this subtree.
static u32
build_hw_recursive(const BVHNode* sw, int sw_idx, const Triangle* tris, HWBoxNode* box_nodes, int& box_count,
                   HWTriNode* tri_nodes, int& tri_count, u32 tri_base_off) {
    const BVHNode& sw_node = sw[sw_idx];

    if (sw_node.tri_idx >= 0) {
        // ── Leaf: create a triangle node ──
        int ti = tri_count++;
        HWTriNode& tn = tri_nodes[ti];
        const Triangle& t = tris[sw_node.tri_idx];
        tn.v0[0] = t.v0.x;
        tn.v0[1] = t.v0.y;
        tn.v0[2] = t.v0.z;
        tn.v1[0] = t.v1.x;
        tn.v1[1] = t.v1.y;
        tn.v1[2] = t.v1.z;
        tn.v2[0] = t.v2.x;
        tn.v2[1] = t.v2.y;
        tn.v2[2] = t.v2.z;
        tn.reserved0 = 0;
        tn.geom_id = 0;
        tn.reserved1 = 0;
        tn.tri_id = (u32)sw_node.tri_idx;  // byte 48: DW2 on hit
        tn.reserved2 = 0;
        tn.reserved3 = 0;
        tn.id = (u32)sw_node.tri_idx;  // byte 60: secondary copy

        u32 byte_off = tri_base_off + (u32)(ti * 64);
        return hw_ptr(byte_off, HW_NODE_TRIANGLE);
    }

    // ── Internal: create a BVH4 box node ──
    int children[4];
    int nc = gather_children(sw, sw_idx, children);

    int bi = box_count++;  // reserve slot before recursing

    // Recurse on each effective child
    u32 child_ptrs[4];
    for (int i = 0; i < nc; i++)
        child_ptrs[i] =
            build_hw_recursive(sw, children[i], tris, box_nodes, box_count, tri_nodes, tri_count, tri_base_off);

    // Fill box node
    HWBoxNode& bn = box_nodes[bi];
    memset(&bn, 0, sizeof(bn));

    for (int i = 0; i < nc; i++) {
        const AABB& bb = sw[children[i]].aabb;
        bn.bbox[i][0][0] = bb.mn.x;
        bn.bbox[i][0][1] = bb.mn.y;
        bn.bbox[i][0][2] = bb.mn.z;
        bn.bbox[i][1][0] = bb.mx.x;
        bn.bbox[i][1][1] = bb.mx.y;
        bn.bbox[i][1][2] = bb.mx.z;
        bn.child[i] = child_ptrs[i];
    }
    // Unused slots: degenerate AABB (guaranteed miss) + INVALID pointer
    for (int i = nc; i < 4; i++) {
        bn.bbox[i][0][0] = bn.bbox[i][0][1] = bn.bbox[i][0][2] = 1e30f;
        bn.bbox[i][1][0] = bn.bbox[i][1][1] = bn.bbox[i][1][2] = -1e30f;
        bn.child[i] = HW_NODE_INVALID;
    }

    u32 byte_off = (u32)(bi * 128);
    return hw_ptr(byte_off, HW_NODE_BOX32);
}

struct HWBvhStats {
    int leaf_depth_min;
    int leaf_depth_max;
    f32 leaf_depth_mean;
    int leaf_tri_min;  // always 1 (one triangle per leaf)
    int leaf_tri_max;
    f32 leaf_tri_mean;
};

struct HWBvh {
    u8* data;      // CPU-side buffer (new[])
    size_t size;        // bytes
    u32 root_ptr;  // hardware node pointer for the root
    int num_box;        // number of box nodes
    int num_tri;        // number of triangle nodes
    HWBvhStats stats;
};

static HWBvh
build_hw_bvh(Arena* arena, const BVHNode* sw_nodes, int /*num_sw_nodes*/, const Triangle* tris, int num_tris) {
    if (num_tris == 0) return {};

    // Count nodes
    int n_internal = 0, n_leaf = 0;
    count_hw_nodes(sw_nodes, 0, n_internal, n_leaf);
    printf("HW BVH: %d box nodes, %d triangle nodes\n", n_internal, n_leaf);

    // Allocate buffer: box nodes first (128-byte aligned sections),
    // then triangle nodes (64-byte aligned).
    u32 tri_base_off = (u32)(n_internal * 128);
    size_t total = (size_t)n_internal * 128 + (size_t)n_leaf * 64;

    // Allocate with 256-byte alignment for the resource descriptor
    u8* buf = ArenaPushAligned<u8>(arena, (total + 255) & ~255ull, 256);
    memset(buf, 0, total);

    HWBoxNode* box_nodes = (HWBoxNode*)buf;
    HWTriNode* tri_nodes = (HWTriNode*)(buf + tri_base_off);

    int box_count = 0, tri_count = 0;
    u32 root_ptr = build_hw_recursive(sw_nodes, 0, tris, box_nodes, box_count, tri_nodes, tri_count, tri_base_off);

    assert(box_count == n_internal);
    assert(tri_count == n_leaf);

    HWBvh bvh;
    bvh.data = buf;
    bvh.size = total;
    bvh.root_ptr = root_ptr;
    bvh.num_box = n_internal;
    bvh.num_tri = n_leaf;

    // Compute leaf depth stats by walking the HW BVH
    bvh.stats = {};
    bvh.stats.leaf_depth_min = INT_MAX;
    bvh.stats.leaf_tri_min = 1;
    bvh.stats.leaf_tri_max = 1;
    bvh.stats.leaf_tri_mean = 1.0f;
    int depth_sum = 0, leaf_count = 0;
    struct StackEntry {
        u32 ptr;
        int depth;
    };
    StackEntry stk[256];
    int sp = 0;
    stk[sp++] = {root_ptr, 0};
    while (sp > 0) {
        auto [ptr, depth] = stk[--sp];
        u32 type = ptr & 7u;
        u32 byte_off = (ptr & ~7u) << 3;
        if (type == HW_NODE_TRIANGLE) {
            leaf_count++;
            depth_sum += depth;
            if (depth < bvh.stats.leaf_depth_min) bvh.stats.leaf_depth_min = depth;
            if (depth > bvh.stats.leaf_depth_max) bvh.stats.leaf_depth_max = depth;
        } else if (type == HW_NODE_BOX32) {
            const HWBoxNode* box = (const HWBoxNode*)(buf + byte_off);
            for (int i = 0; i < 4; i++)
                if (box->child[i] != HW_NODE_INVALID) stk[sp++] = {box->child[i], depth + 1};
        }
    }
    bvh.stats.leaf_depth_mean = leaf_count > 0 ? (f32)depth_sum / leaf_count : 0;
    printf("HW BVH leaf depth: min=%d max=%d mean=%.1f (%d leaves)\n", bvh.stats.leaf_depth_min,
           bvh.stats.leaf_depth_max, bvh.stats.leaf_depth_mean, leaf_count);

    return bvh;
}

// ─── BVH Resource Descriptor (Table 54) ────────────────────────────────────
// Returns 4 DWORDs to be passed as sgpr_r[4] to IMAGE_BVH_INTERSECT_RAY.
static void
make_bvh_descriptor(u64 gpu_base_addr, u64 num_nodes_m1, u32 desc[4]) {
    assert((gpu_base_addr & 0xff) == 0 && "BVH base address must be 256-byte aligned");

    // The "Base Address" field (bits 39:0) stores the 256-byte PAGE NUMBER,
    // i.e. gpu_base_addr >> 8.  This lets it address up to 48 bits:
    //   actual byte address = field_value << 8
    // (Hardware implicitly appends 8 zero bits for the 256-byte alignment.)
    u64 page = gpu_base_addr >> 8;
    assert((page >> 40) == 0 && "BVH address exceeds 48-bit addressable range");

    //  DW0 [31:0]  = page[31:0]
    desc[0] = (u32)(page & 0xffffffffull);

    //  DW1 [7:0]   = page[39:32]
    //  DW1 [30:23] = box_growing_amount (ULPs) = 0
    //  DW1 [31]    = box_sorting_enable = 1  (sort children closest-first)
    desc[1] = (u32)((page >> 32) & 0xffull) | (1u << 31);  // box_sorting_enable

    //  DW2 [31:0]  = num_nodes_m1[31:0]  (Size field bits 95:64)
    desc[2] = (u32)(num_nodes_m1 & 0xffffffffull);

    //  DW3 [9:0]   = num_nodes_m1[41:32]
    //  DW3 [23]    = pointer_flags = 0
    //  DW3 [24]    = triangle_return_mode = 0  {t_num,t_denom,tri_id,hit_status}
    //  DW3 [26:25] = llc_stream = 0
    //  DW3 [27]    = big_page = 0
    //  DW3 [31:28] = type = 0x8  (required by spec)
    desc[3] = (u32)((num_nodes_m1 >> 32) & 0x3ffull) | (0x8u << 28);
}

