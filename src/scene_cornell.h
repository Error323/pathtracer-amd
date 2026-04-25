#pragma once
#include "scene.h"
#include "loader.h"

// Cornell box with glass Stanford Dragon
static Scene build_scene_cornell(Arena *arena) {
    Scene s = {};

    // Materials
    s.num_mats = 10;
    s.mats = ArenaPush<Material>(arena, s.num_mats);
    s.mats[0] = {make_float3(0.73f, 0.73f, 0.73f), make_float3(0,0,0), MAT_DIFFUSE};  // white
    s.mats[1] = {make_float3(0.65f, 0.05f, 0.05f), make_float3(0,0,0), MAT_DIFFUSE};  // red
    s.mats[2] = {make_float3(0.12f, 0.45f, 0.15f), make_float3(0,0,0), MAT_DIFFUSE};  // green
    s.mats[3] = {make_float3(1, 1, 1), make_float3(17, 14, 10), MAT_LIGHT};            // warm light
    s.mats[4] = {make_float3(0.8f, 0.2f, 0.2f), make_float3(0,0,0), MAT_DIFFUSE};     // plastic
    s.mats[5] = {make_float3(0.9f, 0.9f, 0.9f), make_float3(0,0,0), MAT_GLASS};       // glass
    s.mats[6] = {make_float3(0.35f, 0.02f, 0.02f), make_float3(0,0,0), MAT_DIFFUSE};  // dark red
    s.mats[7] = {make_float3(0.06f, 0.25f, 0.08f), make_float3(0,0,0), MAT_DIFFUSE};  // dark green
    s.mats[8] = {make_float3(0.15f, 0.15f, 0.55f), make_float3(0,0,0), MAT_DIFFUSE};  // blue
    s.mats[9] = {make_float3(0.08f, 0.08f, 0.30f), make_float3(0,0,0), MAT_DIFFUSE};  // dark blue

    // Cornell box geometry
    Triangle *box_tris = ArenaPush<Triangle>(arena, 256);
    int num_box = 0;

    // Floor (white)
    add_quad(box_tris, num_box,
        make_float3(0, 0, 0), make_float3(5.55f, 0, 0),
        make_float3(5.55f, 0, -5.55f), make_float3(0, 0, -5.55f), 0);
    // Ceiling (white)
    add_quad(box_tris, num_box,
        make_float3(0, 4.48f, 0), make_float3(0, 4.48f, -5.55f),
        make_float3(5.55f, 4.48f, -5.55f), make_float3(5.55f, 4.48f, 0), 0);
    // Back wall (blue checker)
    add_checker_wall(box_tris, num_box,
        make_float3(0, 0, -5.55f), make_float3(5.55f, 0, -5.55f),
        make_float3(5.55f, 4.48f, -5.55f), make_float3(0, 4.48f, -5.55f), 8, 9, 4);
    // Left wall (red checker)
    add_checker_wall(box_tris, num_box,
        make_float3(0, 0, 0), make_float3(0, 0, -5.55f),
        make_float3(0, 4.48f, -5.55f), make_float3(0, 4.48f, 0), 1, 6, 4);
    // Right wall (green checker)
    add_checker_wall(box_tris, num_box,
        make_float3(5.55f, 0, 0), make_float3(5.55f, 4.48f, 0),
        make_float3(5.55f, 4.48f, -5.55f), make_float3(5.55f, 0, -5.55f), 2, 7, 4);
    // Light (normal faces down)
    add_quad(box_tris, num_box,
        make_float3(2.13f, 4.47f, -2.27f), make_float3(2.13f, 4.47f, -3.32f),
        make_float3(3.43f, 4.47f, -3.32f), make_float3(3.43f, 4.47f, -2.27f), 3);

    // Glass dragon
    Triangle *dragon_tris = nullptr;
    int num_dragon = 0;
    load_obj(arena, "models/dragon.obj", dragon_tris, num_dragon, 5);
    transform_obj(dragon_tris, num_dragon, 4.0f, make_float3(2.78f, 1.6f, -2.78f), 80.f);

    // Merge
    s.num_tris = num_box + num_dragon;
    s.tris = ArenaPush<Triangle>(arena, s.num_tris);
    memcpy(s.tris, box_tris, num_box * sizeof(Triangle));
    memcpy(s.tris + num_box, dragon_tris, num_dragon * sizeof(Triangle));

    // Camera
    s.cam.pos = make_float3(2.78f, 1.72f, 2.0f);
    s.cam.yaw = 0;
    s.cam.pitch = 0;
    s.cam.fov = 60.0f * (float)M_PI / 180.0f;
    s.cam.aperture = 0;
    s.cam.focus_dist = 5.0f;

    return s;
}
