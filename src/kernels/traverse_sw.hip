#pragma once
#include "../math.h"
#include "../scene.h"
#include "../bvh.h"
#include "../constants.h"
#include <cfloat>

struct Ray {
    float3 origin;
    float3 dir;
    float3 inv_dir;
};

__device__ inline Ray make_ray(float3 o, float3 d) {
    Ray r;
    r.origin = o;
    r.dir = d;
    r.inv_dir = make_float3(1.0f / d.x, 1.0f / d.y, 1.0f / d.z);
    return r;
}

struct HitInfo {
    float    t;
    float3   normal;
    uint32_t mat_id;
    float    bary_u, bary_v;  // barycentric coordinates for wireframe debug
};

__device__ inline bool ray_aabb(const Ray &ray, const AABB &box, float t_max) {
    float3 t0 = vmul(box.mn - ray.origin, ray.inv_dir);
    float3 t1 = vmul(box.mx - ray.origin, ray.inv_dir);
    float3 tmin = fminf3(t0, t1);
    float3 tmax = fmaxf3(t0, t1);
    float enter = fmaxf(fmaxf(tmin.x, tmin.y), tmin.z);
    float exit  = fminf(fminf(tmax.x, tmax.y), tmax.z);
    return enter <= exit && exit >= 0.0f && enter < t_max;
}

__device__ inline bool ray_triangle(const Ray &ray, const Triangle &tri,
                                     float t_max, HitInfo &hit) {
    float3 e1 = tri.v1 - tri.v0;
    float3 e2 = tri.v2 - tri.v0;
    float3 h = cross(ray.dir, e2);
    float a = dot(e1, h);
    if (fabsf(a) < RAY_DEGEN_EPS) return false;

    float f = 1.0f / a;
    float3 s = ray.origin - tri.v0;
    float u = f * dot(s, h);
    if (u < 0.0f || u > 1.0f) return false;

    float3 q = cross(s, e1);
    float v = f * dot(ray.dir, q);
    if (v < 0.0f || u + v > 1.0f) return false;

    float t = f * dot(e2, q);
    if (t < RAY_EPSILON || t >= t_max) return false;

    hit.t = t;
    float w = 1.0f - u - v;
    hit.normal = normalize(tri.n0 * w + tri.n1 * u + tri.n2 * v);
    hit.mat_id = tri.mat_id;
    hit.bary_u = u;
    hit.bary_v = v;
    return true;
}

__device__ inline bool bvh_traverse(const Ray &ray, const BVHNode *nodes, int /*num_nodes*/,
                                     const Triangle *tris, HitInfo &hit,
                                     int &box_hits, int &tri_hits) {
    hit.t = FLT_MAX;
    bool found = false;

    int stack[64];
    int sp = 0;
    stack[sp++] = 0;

    while (sp > 0) {
        int idx = stack[--sp];
        const BVHNode &node = nodes[idx];

        if (!ray_aabb(ray, node.aabb, hit.t)) continue;
        box_hits++;

        if (node.tri_idx >= 0) {
            HitInfo tmp;
            if (ray_triangle(ray, tris[node.tri_idx], hit.t, tmp)) {
                tri_hits++;
                hit = tmp;
                found = true;
            }
        } else {
            stack[sp++] = node.left;
            stack[sp++] = node.right;
        }
    }
    return found;
}
