#pragma once
#include "math.h"
#include "scene.h"
#include "constants.h"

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

static inline float aabb_surface_area(const AABB &b) {
    float3 d = b.mx - b.mn;
    return 2.0f * (d.x * d.y + d.y * d.z + d.z * d.x);
}

static inline float3 tri_centroid(const Triangle &t) {
    return (t.v0 + t.v1 + t.v2) * (1.0f / 3.0f);
}

// ─── SAH binned BVH builder ────────────────────────────────────────────────
// Evaluates NUM_BINS-1 split candidates per axis, picks the cheapest.
// Falls back to equal-count split if SAH can't find a good partition.

static constexpr int NUM_BINS = 16;

struct Bin {
    AABB  bounds;
    int   count;
};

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

    // Compute centroid bounds
    AABB centroid_bounds;
    {
        float3 c0 = tri_centroid(tris[tri_indices[start]]);
        centroid_bounds.mn = c0;
        centroid_bounds.mx = c0;
        for (int i = start + 1; i < end; i++) {
            float3 c = tri_centroid(tris[tri_indices[i]]);
            centroid_bounds.mn = fminf3(centroid_bounds.mn, c);
            centroid_bounds.mx = fmaxf3(centroid_bounds.mx, c);
        }
    }

    // Try SAH binned split on each axis, pick the best
    float best_cost = 1e30f;
    int   best_axis = -1;
    int   best_split_bin = -1;

    float3 cb_extent = centroid_bounds.mx - centroid_bounds.mn;
    float cb_ext[3] = {cb_extent.x, cb_extent.y, cb_extent.z};
    float cb_min[3] = {centroid_bounds.mn.x, centroid_bounds.mn.y, centroid_bounds.mn.z};

    for (int axis = 0; axis < 3; axis++) {
        if (cb_ext[axis] < RAY_DEGEN_EPS) continue;  // degenerate axis

        // Initialize bins
        Bin bins[NUM_BINS];
        for (int b = 0; b < NUM_BINS; b++) {
            bins[b].bounds.mn = make_float3( 1e30f,  1e30f,  1e30f);
            bins[b].bounds.mx = make_float3(-1e30f, -1e30f, -1e30f);
            bins[b].count = 0;
        }

        // Assign triangles to bins by centroid
        float scale = (float)NUM_BINS / cb_ext[axis];
        for (int i = start; i < end; i++) {
            float3 c = tri_centroid(tris[tri_indices[i]]);
            float cv = (axis == 0 ? c.x : (axis == 1 ? c.y : c.z));
            int b = (int)((cv - cb_min[axis]) * scale);
            if (b < 0) b = 0;
            if (b >= NUM_BINS) b = NUM_BINS - 1;
            bins[b].count++;
            bins[b].bounds = union_aabb(bins[b].bounds, tri_aabb(tris[tri_indices[i]]));
        }

        // Sweep from left: prefix surface area and count
        float left_area[NUM_BINS - 1];
        int   left_count[NUM_BINS - 1];
        {
            AABB running = bins[0].bounds;
            int  rc = bins[0].count;
            for (int s = 0; s < NUM_BINS - 1; s++) {
                left_area[s]  = aabb_surface_area(running);
                left_count[s] = rc;
                if (s + 1 < NUM_BINS - 1) {
                    running = union_aabb(running, bins[s + 1].bounds);
                    rc += bins[s + 1].count;
                }
            }
        }

        // Sweep from right: evaluate cost at each split
        {
            AABB running = bins[NUM_BINS - 1].bounds;
            int  rc = bins[NUM_BINS - 1].count;
            for (int s = NUM_BINS - 2; s >= 0; s--) {
                float right_area = aabb_surface_area(running);
                int   right_count = rc;
                float cost = left_area[s] * left_count[s] + right_area * right_count;
                if (cost < best_cost) {
                    best_cost = cost;
                    best_axis = axis;
                    best_split_bin = s;
                }
                if (s > 0) {
                    running = union_aabb(running, bins[s].bounds);
                    rc += bins[s].count;
                }
            }
        }
    }

    // Partition using the best split
    int mid = start;
    if (best_axis >= 0) {
        float scale = (float)NUM_BINS / cb_ext[best_axis];
        // Partition: bins [0..best_split_bin] go left, rest go right
        int i = start, j = end - 1;
        while (i <= j) {
            float3 c = tri_centroid(tris[tri_indices[i]]);
            float cv = (best_axis == 0 ? c.x : (best_axis == 1 ? c.y : c.z));
            int b = (int)((cv - cb_min[best_axis]) * scale);
            if (b < 0) b = 0;
            if (b >= NUM_BINS) b = NUM_BINS - 1;
            if (b <= best_split_bin) {
                i++;
            } else {
                int tmp = tri_indices[i];
                tri_indices[i] = tri_indices[j];
                tri_indices[j] = tmp;
                j--;
            }
        }
        mid = i;
    }

    // Fallback: equal-count split if SAH partition is degenerate
    if (mid == start || mid == end)
        mid = start + count / 2;

    node.tri_idx = -1;
    node.left = build_bvh_recursive(nodes, node_count, tri_indices, start, mid, tris);
    node.right = build_bvh_recursive(nodes, node_count, tri_indices, mid, end, tris);
    return idx;
}

static void build_bvh(Arena *arena, const Triangle *tris, int num_tris,
                       BVHNode *&h_nodes, int &num_nodes) {
    int *indices = ArenaPush<int>(arena, num_tris);
    for (int i = 0; i < num_tris; i++) indices[i] = i;

    h_nodes = ArenaPush<BVHNode>(arena, 2 * num_tris);
    num_nodes = 0;
    build_bvh_recursive(h_nodes, num_nodes, indices, 0, num_tris, tris);
}
