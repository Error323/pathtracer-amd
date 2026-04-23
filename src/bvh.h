#pragma once
#include "math.h"
#include "scene.h"

struct AABB {
    float3 mn, mx;
};

struct BVHNode {
    AABB   aabb;
    int    left;
    int    right;
    int    tri_idx;   // >= 0 if leaf, -1 if internal
};

static inline AABB tri_aabb(const Triangle &t) {
    return {fminf3(fminf3(t.v0, t.v1), t.v2), fmaxf3(fmaxf3(t.v0, t.v1), t.v2)};
}

static inline AABB union_aabb(const AABB &a, const AABB &b) {
    return {fminf3(a.mn, b.mn), fmaxf3(a.mx, b.mx)};
}

static inline float3 tri_centroid(const Triangle &t) {
    return (t.v0 + t.v1 + t.v2) * (1.0f / 3.0f);
}

static int build_bvh_recursive(BVHNode *nodes, int &node_count,
                                int *tri_indices, int start, int end,
                                const Triangle *tris) {
    int idx = node_count++;
    BVHNode &node = nodes[idx];

    AABB bounds = tri_aabb(tris[tri_indices[start]]);
    for (int i = start + 1; i < end; i++)
        bounds = union_aabb(bounds, tri_aabb(tris[tri_indices[i]]));
    node.aabb = bounds;

    int count = end - start;
    if (count == 1) {
        node.tri_idx = tri_indices[start];
        node.left = -1;
        node.right = -1;
        return idx;
    }

    float3 extent = bounds.mx - bounds.mn;
    int axis = 0;
    if (extent.y > extent.x) axis = 1;
    if (extent.z > (axis == 0 ? extent.x : extent.y)) axis = 2;

    float mid_val = 0;
    for (int i = start; i < end; i++) {
        float3 c = tri_centroid(tris[tri_indices[i]]);
        mid_val += (axis == 0 ? c.x : (axis == 1 ? c.y : c.z));
    }
    mid_val /= count;

    int mid = start;
    for (int i = start; i < end; i++) {
        float3 c = tri_centroid(tris[tri_indices[i]]);
        float cv = (axis == 0 ? c.x : (axis == 1 ? c.y : c.z));
        if (cv < mid_val) {
            int tmp = tri_indices[mid];
            tri_indices[mid] = tri_indices[i];
            tri_indices[i] = tmp;
            mid++;
        }
    }
    if (mid == start || mid == end) mid = start + count / 2;

    node.tri_idx = -1;
    node.left = build_bvh_recursive(nodes, node_count, tri_indices, start, mid, tris);
    node.right = build_bvh_recursive(nodes, node_count, tri_indices, mid, end, tris);
    return idx;
}

static void build_bvh(const Triangle *tris, int num_tris,
                       BVHNode *&h_nodes, int &num_nodes) {
    int *indices = new int[num_tris];
    for (int i = 0; i < num_tris; i++) indices[i] = i;

    h_nodes = new BVHNode[2 * num_tris];
    num_nodes = 0;
    build_bvh_recursive(h_nodes, num_nodes, indices, 0, num_tris, tris);
    delete[] indices;
}
