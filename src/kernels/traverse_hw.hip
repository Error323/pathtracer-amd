// ─── GCC __vector_size__ types required by the AMDGCN builtin ───────────────
// The builtin signature (BuiltinsAMDGPU.def "V4UiUifV4fV4fV4fV4Ui") uses
// GCC-style __vector_size__ vectors, not HIP's ext_vector_type float4/uint4.

typedef f32 hw_v4f __attribute__((__vector_size__(16)));
typedef unsigned int hw_v4u __attribute__((__vector_size__(16)));

// Helper: pack 3 floats + w=0 into hw_v4f
__device__ inline hw_v4f
make_v4f(f32 x, f32 y, f32 z) {
    hw_v4f v = {x, y, z, 0.f};
    return v;
}

// Helper: unpack hw_v4u element
__device__ inline u32
v4u_get(hw_v4u v, int i) {
    return ((const u32*)&v)[i];
}

// ─── Hardware BVH traversal ─────────────────────────────────────────────────
//
// Uses IMAGE_BVH_INTERSECT_RAY to offload ray-box and ray-triangle tests to
// the RDNA3 Ray Accelerator (RA) unit.  Stack management is done in VGPRs
// (simpler than DS_BVH_STACK_RTN — can be upgraded in Phase 5).
//
// Box node  result: 4 child ptrs sorted by t  (HW_NODE_INVALID = no hit)
// Triangle  result: { t_num(f32), t_denom(f32), tri_id(u32), hit_status(u32) }

__device__ inline b32
hw_bvh_traverse(const Ray& ray,
                uint4 desc,            // BVH resource descriptor (sgpr_r[4])
                u32 root_ptr,     // root node pointer
                const Triangle* tris,  // for normal / material lookup after hit
                HitInfo& hit, int& box_hits, int& tri_hits) {
    hit.t = FLT_MAX;
    b32 found = false;

    // VGPR traversal stack
    u32 stack[64];
    int sp = 0;
    stack[sp++] = root_ptr;

    hw_v4f origin = make_v4f(ray.origin.x, ray.origin.y, ray.origin.z);
    hw_v4f dir = make_v4f(ray.dir.x, ray.dir.y, ray.dir.z);
    hw_v4f inv_dir = make_v4f(ray.inv_dir.x, ray.inv_dir.y, ray.inv_dir.z);

    // Descriptor as hw_v4u for the builtin
    hw_v4u hw_desc;
    ((u32*)&hw_desc)[0] = desc.x;
    ((u32*)&hw_desc)[1] = desc.y;
    ((u32*)&hw_desc)[2] = desc.z;
    ((u32*)&hw_desc)[3] = desc.w;

    f32 tmax = FLT_MAX;

    // Safety: cap iterations to prevent GPU watchdog timeout if format is wrong
    constexpr int MAX_ITER = 512;
    int iter = 0;

    while (sp > 0 && iter++ < MAX_ITER) {
        u32 node_ptr = stack[--sp];
        u32 node_type = node_ptr & 7u;

        hw_v4u r = __builtin_amdgcn_image_bvh_intersect_ray(node_ptr, tmax, origin, dir, inv_dir, hw_desc);

        u32 r0 = v4u_get(r, 0);
        u32 r1 = v4u_get(r, 1);
        u32 r2 = v4u_get(r, 2);
        u32 r3 = v4u_get(r, 3);

        if (node_type == HW_NODE_BOX32) {
            // Result: 4 child pointers sorted closest-first.
            // Push in reverse so closest is popped first.
            // Bounds-check stack to prevent overflow if format is wrong.
            if (r0 != HW_NODE_INVALID) box_hits++;
            if (r3 != HW_NODE_INVALID && sp < 60) stack[sp++] = r3;
            if (r2 != HW_NODE_INVALID && sp < 60) stack[sp++] = r2;
            if (r1 != HW_NODE_INVALID && sp < 60) stack[sp++] = r1;
            if (r0 != HW_NODE_INVALID && sp < 60) stack[sp++] = r0;
        } else {
            // Triangle result: { t_num, t_denom, tri_id, hit_status }
            if (r3) {  // hit_status != 0
                tri_hits++;
                f32 t = __uint_as_float(r0) / __uint_as_float(r1);
                if (t > RAY_EPSILON && t < hit.t) {
                    hit.t = t;
                    tmax = t;  // tighten ray extent — culls farther hits

                    const Triangle& tri = tris[r2];
                    // Recompute barycentrics for smooth normal interpolation
                    float3 e1 = tri.v1 - tri.v0;
                    float3 e2 = tri.v2 - tri.v0;
                    float3 h = cross(ray.dir, e2);
                    f32 a = dot(e1, h);
                    f32 f = 1.0f / a;
                    float3 s = ray.origin - tri.v0;
                    f32 bary_u = f * dot(s, h);
                    float3 q = cross(s, e1);
                    f32 bary_v = f * dot(ray.dir, q);
                    f32 bary_w = 1.0f - bary_u - bary_v;
                    hit.normal = normalize(tri.n0 * bary_w + tri.n1 * bary_u + tri.n2 * bary_v);
                    hit.mat_id = tri.mat_id;
                    hit.bary_u = bary_u;
                    hit.bary_v = bary_v;
                    found = true;
                }
            }
        }
    }
    return found;
}

