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

static void build_cornell_box(Arena *arena, Triangle *&h_tris, int &num_tris,
                               Material *&h_mats, int &num_mats) {
    num_mats = 10;
    h_mats = ArenaPush<Material>(arena, num_mats);
    h_mats[0] = {make_float3(0.73f, 0.73f, 0.73f), make_float3(0,0,0), MAT_DIFFUSE};  // white
    h_mats[1] = {make_float3(0.65f, 0.05f, 0.05f), make_float3(0,0,0), MAT_DIFFUSE};  // red
    h_mats[2] = {make_float3(0.12f, 0.45f, 0.15f), make_float3(0,0,0), MAT_DIFFUSE};  // green
    h_mats[3] = {make_float3(1, 1, 1), make_float3(17, 14, 10), MAT_LIGHT};            // warm light
    h_mats[4] = {make_float3(0.8f, 0.2f, 0.2f), make_float3(0,0,0), MAT_DIFFUSE};     // plastic
    h_mats[5] = {make_float3(1.0f, 1.0f, 1.0f), make_float3(0,0,0), MAT_GLASS};       // glass
    h_mats[6] = {make_float3(0.35f, 0.02f, 0.02f), make_float3(0,0,0), MAT_DIFFUSE};  // dark red
    h_mats[7] = {make_float3(0.06f, 0.25f, 0.08f), make_float3(0,0,0), MAT_DIFFUSE};  // dark green
    h_mats[8] = {make_float3(0.15f, 0.15f, 0.55f), make_float3(0,0,0), MAT_DIFFUSE};  // blue
    h_mats[9] = {make_float3(0.08f, 0.08f, 0.30f), make_float3(0,0,0), MAT_DIFFUSE};  // dark blue

    num_tris = 0;
    h_tris = ArenaPush<Triangle>(arena, 256);  // enough for checker walls

    // Floor (white)
    add_quad(h_tris, num_tris,
        make_float3(0, 0, 0), make_float3(5.55f, 0, 0),
        make_float3(5.55f, 0, -5.55f), make_float3(0, 0, -5.55f), 0);

    // Ceiling (white)
    add_quad(h_tris, num_tris,
        make_float3(0, 4.48f, 0), make_float3(0, 4.48f, -5.55f),
        make_float3(5.55f, 4.48f, -5.55f), make_float3(5.55f, 4.48f, 0), 0);

    // Back wall (blue checker)
    add_checker_wall(h_tris, num_tris,
        make_float3(0, 0, -5.55f), make_float3(5.55f, 0, -5.55f),
        make_float3(5.55f, 4.48f, -5.55f), make_float3(0, 4.48f, -5.55f), 8, 9, 4);

    // Left wall (red checker)
    add_checker_wall(h_tris, num_tris,
        make_float3(0, 0, 0), make_float3(0, 0, -5.55f),
        make_float3(0, 4.48f, -5.55f), make_float3(0, 4.48f, 0), 1, 6, 4);

    // Right wall (green checker)
    add_checker_wall(h_tris, num_tris,
        make_float3(5.55f, 0, 0), make_float3(5.55f, 4.48f, 0),
        make_float3(5.55f, 4.48f, -5.55f), make_float3(5.55f, 0, -5.55f), 2, 7, 4);

    // Light (small quad on ceiling)
    add_quad(h_tris, num_tris,
        make_float3(2.13f, 4.47f, -2.27f), make_float3(3.43f, 4.47f, -2.27f),
        make_float3(3.43f, 4.47f, -3.32f), make_float3(2.13f, 4.47f, -3.32f), 3);

}
