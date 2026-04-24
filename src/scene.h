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
    uint32_t mat_id;
};

struct Camera {
    float3 pos;
    float  yaw;
    float  pitch;
    float  fov;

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
    tris[count++] = {a, b, c, mat};
    tris[count++] = {a, c, d, mat};
}

static void build_cornell_box(Arena *arena, Triangle *&h_tris, int &num_tris,
                               Material *&h_mats, int &num_mats) {
    num_mats = 5;
    h_mats = ArenaPush<Material>(arena, num_mats);
    h_mats[0] = {make_float3(0.73f, 0.73f, 0.73f), make_float3(0,0,0), MAT_DIFFUSE};
    h_mats[1] = {make_float3(0.65f, 0.05f, 0.05f), make_float3(0,0,0), MAT_DIFFUSE};
    h_mats[2] = {make_float3(0.12f, 0.45f, 0.15f), make_float3(0,0,0), MAT_DIFFUSE};
    h_mats[3] = {make_float3(1, 1, 1), make_float3(15, 15, 15), MAT_LIGHT};
    h_mats[4] = {make_float3(0.999f, 0.999f, 0.999f), make_float3(0,0,0), MAT_MIRROR};

    num_tris = 0;
    h_tris = ArenaPush<Triangle>(arena, 64);

    // Floor (white)
    add_quad(h_tris, num_tris,
        make_float3(0, 0, 0), make_float3(5.55f, 0, 0),
        make_float3(5.55f, 0, -5.55f), make_float3(0, 0, -5.55f), 0);

    // Ceiling (white)
    add_quad(h_tris, num_tris,
        make_float3(0, 5.55f, 0), make_float3(0, 5.55f, -5.55f),
        make_float3(5.55f, 5.55f, -5.55f), make_float3(5.55f, 5.55f, 0), 0);

    // Back wall (white)
    add_quad(h_tris, num_tris,
        make_float3(0, 0, -5.55f), make_float3(5.55f, 0, -5.55f),
        make_float3(5.55f, 5.55f, -5.55f), make_float3(0, 5.55f, -5.55f), 0);

    // Left wall (red)
    add_quad(h_tris, num_tris,
        make_float3(0, 0, 0), make_float3(0, 0, -5.55f),
        make_float3(0, 5.55f, -5.55f), make_float3(0, 5.55f, 0), 1);

    // Right wall (green)
    add_quad(h_tris, num_tris,
        make_float3(5.55f, 0, 0), make_float3(5.55f, 5.55f, 0),
        make_float3(5.55f, 5.55f, -5.55f), make_float3(5.55f, 0, -5.55f), 2);

    // Light (small quad on ceiling)
    add_quad(h_tris, num_tris,
        make_float3(2.13f, 5.54f, -2.27f), make_float3(3.43f, 5.54f, -2.27f),
        make_float3(3.43f, 5.54f, -3.32f), make_float3(2.13f, 5.54f, -3.32f), 3);

    // Tall box (mirror)
    float3 b1_min = make_float3(3.6f, 0.0f, -3.8f);
    float3 b1_max = make_float3(5.0f, 3.3f, -2.4f);
    add_quad(h_tris, num_tris,
        make_float3(b1_min.x, b1_min.y, b1_max.z), make_float3(b1_max.x, b1_min.y, b1_max.z),
        make_float3(b1_max.x, b1_max.y, b1_max.z), make_float3(b1_min.x, b1_max.y, b1_max.z), 4);
    add_quad(h_tris, num_tris,
        make_float3(b1_max.x, b1_min.y, b1_min.z), make_float3(b1_min.x, b1_min.y, b1_min.z),
        make_float3(b1_min.x, b1_max.y, b1_min.z), make_float3(b1_max.x, b1_max.y, b1_min.z), 4);
    add_quad(h_tris, num_tris,
        make_float3(b1_min.x, b1_min.y, b1_min.z), make_float3(b1_min.x, b1_min.y, b1_max.z),
        make_float3(b1_min.x, b1_max.y, b1_max.z), make_float3(b1_min.x, b1_max.y, b1_min.z), 4);
    add_quad(h_tris, num_tris,
        make_float3(b1_max.x, b1_min.y, b1_max.z), make_float3(b1_max.x, b1_min.y, b1_min.z),
        make_float3(b1_max.x, b1_max.y, b1_min.z), make_float3(b1_max.x, b1_max.y, b1_max.z), 4);
    add_quad(h_tris, num_tris,
        make_float3(b1_min.x, b1_max.y, b1_max.z), make_float3(b1_max.x, b1_max.y, b1_max.z),
        make_float3(b1_max.x, b1_max.y, b1_min.z), make_float3(b1_min.x, b1_max.y, b1_min.z), 4);

    // Short box (white diffuse)
    float3 b2_min = make_float3(0.7f, 0.0f, -1.0f);
    float3 b2_max = make_float3(2.1f, 1.65f, -2.4f);
    add_quad(h_tris, num_tris,
        make_float3(b2_min.x, b2_min.y, b2_max.z), make_float3(b2_max.x, b2_min.y, b2_max.z),
        make_float3(b2_max.x, b2_max.y, b2_max.z), make_float3(b2_min.x, b2_max.y, b2_max.z), 0);
    add_quad(h_tris, num_tris,
        make_float3(b2_max.x, b2_min.y, b2_min.z), make_float3(b2_min.x, b2_min.y, b2_min.z),
        make_float3(b2_min.x, b2_max.y, b2_min.z), make_float3(b2_max.x, b2_max.y, b2_min.z), 0);
    add_quad(h_tris, num_tris,
        make_float3(b2_min.x, b2_min.y, b2_min.z), make_float3(b2_min.x, b2_min.y, b2_max.z),
        make_float3(b2_min.x, b2_max.y, b2_max.z), make_float3(b2_min.x, b2_max.y, b2_min.z), 0);
    add_quad(h_tris, num_tris,
        make_float3(b2_max.x, b2_min.y, b2_max.z), make_float3(b2_max.x, b2_min.y, b2_min.z),
        make_float3(b2_max.x, b2_max.y, b2_min.z), make_float3(b2_max.x, b2_max.y, b2_max.z), 0);
    add_quad(h_tris, num_tris,
        make_float3(b2_min.x, b2_max.y, b2_max.z), make_float3(b2_max.x, b2_max.y, b2_max.z),
        make_float3(b2_max.x, b2_max.y, b2_min.z), make_float3(b2_min.x, b2_max.y, b2_min.z), 0);
}
