#pragma once
#include "constants.h"
#include "loader.h"
#include "scene.h"

// Stanford Dragon on a white floor with GI
static Scene
build_scene_dragon(Arena* arena) {
    Scene s = {};

    // Materials
    s.num_mats = 3;
    s.mats = ArenaPush<Material>(arena, s.num_mats);
    s.mats[0] = {make_float3(0.73f, 0.73f, 0.73f), make_float3(0, 0, 0), MAT_DIFFUSE};    // white
    s.mats[1] = {make_float3(1, 1, 1), make_float3(5, 4.5f, 3.5f), MAT_LIGHT};            // warm light
    s.mats[2] = {make_float3(0.999f, 0.999f, 0.999f), make_float3(0, 0, 0), MAT_MIRROR};  // mirror dragon

    // --- Single mesh: ground + light + dragon (all pre-transformed, world space) ---
    s.num_meshes = 1;
    s.meshes = ArenaPush<Mesh>(arena, s.num_meshes);
    memset(s.meshes, 0, s.num_meshes * sizeof(Mesh));

    // Ground plane (large white quad)
    Triangle* ground = ArenaPush<Triangle>(arena, 4);
    int num_ground = 0;
    add_quad(ground, num_ground, make_float3(-5, 0, 5), make_float3(10, 0, 5), make_float3(10, 0, -10),
             make_float3(-5, 0, -10), 0);

    // Area light above the dragon (facing down)
    add_quad(ground, num_ground, make_float3(1.0f, 4.5f, -1.0f), make_float3(1.0f, 4.5f, -4.0f),
             make_float3(4.5f, 4.5f, -4.0f), make_float3(4.5f, 4.5f, -1.0f), 1);

    // Dragon (mirror material)
    Triangle* dragon_tris = nullptr;
    int num_dragon = 0;
    load_obj(arena, "models/dragon.obj", dragon_tris, num_dragon, 2);
    // Rotate to face camera, scale 4x, sit on floor
    transform_obj(dragon_tris, num_dragon, 4.0f, make_float3(2.78f, 1.1f, -2.78f), 80.f);

    // Merge into mesh 0
    Mesh& mesh = s.meshes[0];
    mesh.num_tris = num_ground + num_dragon;
    mesh.tris = ArenaPush<Triangle>(arena, mesh.num_tris);
    memcpy(mesh.tris, ground, num_ground * sizeof(Triangle));
    memcpy(mesh.tris + num_ground, dragon_tris, num_dragon * sizeof(Triangle));

    // --- Instance: single mesh at identity ---
    s.num_instances = 1;
    s.instances = ArenaPush<Scene::InstanceDesc>(arena, s.num_instances);
    s.instances[0].mesh_idx = 0;
    s.instances[0].model_to_world = mat4_identity();
    s.instances[0].mat_offset = 0;

    // Camera
    s.cam.pos = make_float3(2.78f, 2.0f, 3.0f);
    s.cam.yaw = 0;
    s.cam.pitch = -0.15f;
    s.cam.fov = DEFAULT_FOV_DEG * (float)M_PI / 180.0f;
    s.cam.aperture = 0;
    s.cam.focus_dist = DEFAULT_FOCUS_DIST;

    return s;
}
