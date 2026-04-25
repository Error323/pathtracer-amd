#pragma once
#include "scene.h"
#include "constants.h"
#include "loader.h"

// Sponza Atrium with overhead area light
static Scene build_scene_sponza(Arena *arena) {
    Scene s = {};

    // Materials: 0=white diffuse, 1=light, 2=glass
    s.num_mats = 3;
    s.mats = ArenaPush<Material>(arena, s.num_mats);
    s.mats[0] = {make_float3(0.73f, 0.73f, 0.73f), make_float3(0,0,0), MAT_DIFFUSE};
    s.mats[1] = {make_float3(1, 0.95f, 0.8f), make_float3(500, 475, 375), MAT_LIGHT};  // sun
    s.mats[2] = {make_float3(0.15f, 0.2f, 0.6f), make_float3(0,0,0), MAT_DIFFUSE};

    // --- Single mesh: sponza + light + dragon (all pre-transformed, world space) ---
    s.num_meshes = 1;
    s.meshes = ArenaPush<Mesh>(arena, s.num_meshes);
    memset(s.meshes, 0, s.num_meshes * sizeof(Mesh));

    // Load sponza — scale to ~5.5 units, center and place on floor
    // Raw bounds: x[-1921, 1800] y[-126, 1429] z[-1183, 1105]
    Triangle *sponza_tris = nullptr;
    int num_sponza = 0;
    load_obj(arena, "models/sponza.obj", sponza_tris, num_sponza, 0);
    float scale = 5.5f / 3721.f;
    transform_obj(sponza_tris, num_sponza, scale,
                  make_float3(2.78f + 0.09f, 0.19f, -2.78f + 0.06f));

    // Sun-like area light: small, bright, angled through the open roof
    // Tilted quad high up and to the right, simulating sun at ~60° elevation
    Triangle *light_tris = ArenaPush<Triangle>(arena, 2);
    int num_light = 0;
    // Tiny tilted quad far above — sharp directional shadows
    add_quad(light_tris, num_light,
        make_float3(5.5f, 8.0f, -2.5f), make_float3(5.5f, 8.0f, -3.0f),
        make_float3(5.7f, 7.5f, -3.0f), make_float3(5.7f, 7.5f, -2.5f), 1);

    // Glass dragon in the center of the atrium
    Triangle *dragon_tris = nullptr;
    int num_dragon = 0;
    load_obj(arena, "models/dragon.obj", dragon_tris, num_dragon, 2);
    // Scale to fit atrium, rotate to face down the aisle, sit just above floor
    transform_obj(dragon_tris, num_dragon, 0.15f, make_float3(2.78f, 0.24f, -2.78f), 80.f);

    // Merge into mesh 0
    Mesh &mesh = s.meshes[0];
    mesh.num_tris = num_sponza + num_light + num_dragon;
    mesh.tris = ArenaPush<Triangle>(arena, mesh.num_tris);
    int off = 0;
    memcpy(mesh.tris + off, sponza_tris, num_sponza * sizeof(Triangle)); off += num_sponza;
    memcpy(mesh.tris + off, light_tris, num_light * sizeof(Triangle)); off += num_light;
    memcpy(mesh.tris + off, dragon_tris, num_dragon * sizeof(Triangle));

    // --- Instance: single mesh at identity ---
    s.num_instances = 1;
    s.instances = ArenaPush<Scene::InstanceDesc>(arena, s.num_instances);
    s.instances[0].mesh_idx = 0;
    s.instances[0].model_to_world = mat4_identity();
    s.instances[0].mat_offset = 0;

    // Camera inside the atrium at ground level
    s.cam.pos = make_float3(2.78f, 0.6f, -2.78f);
    s.cam.yaw = 0;
    s.cam.pitch = 0;
    s.cam.fov = DEFAULT_FOV_DEG * (float)M_PI / 180.0f;
    s.cam.aperture = 0;
    s.cam.focus_dist = DEFAULT_FOCUS_DIST;

    return s;
}
