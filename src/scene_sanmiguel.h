#pragma once
#include "scene.h"
#include "loader.h"

// San Miguel courtyard
static Scene build_scene_sanmiguel(Arena *arena) {
    Scene s = {};

    // Materials: 0=grey diffuse, 1=sun light
    s.num_mats = 2;
    s.mats = ArenaPush<Material>(arena, s.num_mats);
    s.mats[0] = {make_float3(0.55f, 0.53f, 0.50f), make_float3(0,0,0), MAT_DIFFUSE};  // warm grey
    s.mats[1] = {make_float3(1, 0.95f, 0.8f), make_float3(300, 285, 225), MAT_LIGHT};  // sun

    // Load san miguel — scale to ~5.5 units width, center
    // Raw bounds: x[-22.3, 46.8] (69.0) y[-0.3, 14.6] (14.9) z[-12.0, 14.9] (27.0)
    Triangle *mesh_tris = nullptr;
    int num_mesh = 0;
    load_obj(arena, "models/san-miguel-low-poly.obj", mesh_tris, num_mesh, 0);
    float scale = 5.5f / 69.0f;
    // Center x: raw center ≈ 12.25 → after scale ≈ 0.98
    // Center z: raw center ≈ 1.45 → after scale ≈ 0.12
    // Floor at y ≈ -0.3 → after scale ≈ -0.024
    transform_obj(mesh_tris, num_mesh, scale,
                  make_float3(2.78f - 0.98f, 0.024f, -2.78f - 0.12f));

    // Sun light: small tilted quad high above, angled from the side
    Triangle *light_tris = ArenaPush<Triangle>(arena, 2);
    int num_light = 0;
    add_quad(light_tris, num_light,
        make_float3(5.0f, 6.0f, -2.0f), make_float3(5.0f, 6.0f, -2.3f),
        make_float3(5.2f, 5.5f, -2.3f), make_float3(5.2f, 5.5f, -2.0f), 1);

    // Merge
    s.num_tris = num_mesh + num_light;
    s.tris = ArenaPush<Triangle>(arena, s.num_tris);
    memcpy(s.tris, mesh_tris, num_mesh * sizeof(Triangle));
    memcpy(s.tris + num_mesh, light_tris, num_light * sizeof(Triangle));

    // Camera: in the courtyard looking inward
    s.cam.pos = make_float3(2.78f, 0.5f, -1.5f);
    s.cam.yaw = -0.3f;
    s.cam.pitch = 0;
    s.cam.fov = 60.0f * (float)M_PI / 180.0f;
    s.cam.aperture = 0;
    s.cam.focus_dist = 5.0f;

    return s;
}
