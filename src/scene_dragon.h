#pragma once
#include "scene.h"
#include "loader.h"

// Stanford Dragon on a white floor with GI
static Scene build_scene_dragon(Arena *arena) {
    Scene s = {};

    // Materials
    s.num_mats = 3;
    s.mats = ArenaPush<Material>(arena, s.num_mats);
    s.mats[0] = {make_float3(0.73f, 0.73f, 0.73f), make_float3(0,0,0), MAT_DIFFUSE};  // white
    s.mats[1] = {make_float3(1, 1, 1), make_float3(5, 4.5f, 3.5f), MAT_LIGHT};         // warm light
    s.mats[2] = {make_float3(0.999f, 0.999f, 0.999f), make_float3(0,0,0), MAT_MIRROR}; // mirror dragon

    // Ground plane (large white quad)
    Triangle *ground = ArenaPush<Triangle>(arena, 4);
    int num_ground = 0;
    add_quad(ground, num_ground,
        make_float3(-5, 0, 5), make_float3(10, 0, 5),
        make_float3(10, 0, -10), make_float3(-5, 0, -10), 0);

    // Area light above the dragon (facing down)
    add_quad(ground, num_ground,
        make_float3(1.0f, 4.5f, -1.0f), make_float3(1.0f, 4.5f, -4.0f),
        make_float3(4.5f, 4.5f, -4.0f), make_float3(4.5f, 4.5f, -1.0f), 1);

    // Dragon (mirror material)
    Triangle *dragon_tris = nullptr;
    int num_dragon = 0;
    load_obj(arena, "models/dragon.obj", dragon_tris, num_dragon, 2);
    // Rotate to face camera, scale 4x, sit on floor
    transform_obj(dragon_tris, num_dragon, 4.0f, make_float3(2.78f, 1.1f, -2.78f), 80.f);

    // Merge
    s.num_tris = num_ground + num_dragon;
    s.tris = ArenaPush<Triangle>(arena, s.num_tris);
    memcpy(s.tris, ground, num_ground * sizeof(Triangle));
    memcpy(s.tris + num_ground, dragon_tris, num_dragon * sizeof(Triangle));

    // Camera
    s.cam.pos = make_float3(2.78f, 2.0f, 3.0f);
    s.cam.yaw = 0;
    s.cam.pitch = -0.15f;
    s.cam.fov = 60.0f * (float)M_PI / 180.0f;
    s.cam.aperture = 0;
    s.cam.focus_dist = 5.0f;

    return s;
}
