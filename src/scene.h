#pragma once
#include "math.h"
#include "arena.h"

enum MaterialType : uint32_t {
    MAT_DIFFUSE = 0,
    MAT_MIRROR  = 1,
    MAT_GLASS   = 2,
    MAT_LIGHT   = 3,
};

struct Material {
    float3       albedo;
    float3       emission;
    MaterialType type;
};

struct Triangle {
    float3   v0, v1, v2;
    float3   n0, n1, n2;  // per-vertex normals (for smooth shading)
    uint32_t mat_id;
};

struct Camera {
    float3 pos;
    float  yaw;
    float  pitch;
    float  fov;
    float  aperture;    // 0 = pinhole (no DOF)
    float  focus_dist;  // distance to focal plane

    __host__ __device__ void get_axes(float3 &fwd, float3 &right, float3 &up) const {
        fwd = normalize(make_float3(
            sinf(yaw) * cosf(pitch),
            sinf(pitch),
            -cosf(yaw) * cosf(pitch)
        ));
        right = normalize(cross(fwd, make_float3(0, 1, 0)));
        up = cross(right, fwd);
    }
};

// Scene description returned by build_scene functions
struct Scene {
    Triangle *tris;
    int       num_tris;
    Material *mats;
    int       num_mats;
    Camera    cam;  // initial camera
};

// Helper: add a quad as 2 triangles
static inline void add_quad(Triangle *tris, int &count,
                             float3 a, float3 b, float3 c, float3 d, uint32_t mat) {
    float3 n = normalize(cross(b - a, c - a));
    tris[count++] = {a, b, c, n, n, n, mat};
    tris[count++] = {a, c, d, n, n, n, mat};
}

// Helper: subdivide a quad into an n×n checker grid with alternating materials.
// Corners a,b,c,d must have consistent winding (same as add_quad).
static void add_checker_wall(Triangle *tris, int &count,
                              float3 a, float3 b, float3 c, float3 d,
                              uint32_t mat_a, uint32_t mat_b, int n) {
    for (int j = 0; j < n; j++) {
        for (int i = 0; i < n; i++) {
            float u0 = (float)i / n, u1 = (float)(i + 1) / n;
            float v0 = (float)j / n, v1 = (float)(j + 1) / n;

            // Bilinear interpolation of quad corners
            auto bilerp = [&](float u, float v) {
                return a * ((1 - u) * (1 - v)) + b * (u * (1 - v))
                     + c * (u * v) + d * ((1 - u) * v);
            };

            float3 p00 = bilerp(u0, v0);
            float3 p10 = bilerp(u1, v0);
            float3 p11 = bilerp(u1, v1);
            float3 p01 = bilerp(u0, v1);

            uint32_t mat = ((i + j) % 2 == 0) ? mat_a : mat_b;
            add_quad(tris, count, p00, p10, p11, p01, mat);
        }
    }
}

