#pragma once
#include "constants.h"
#include "loader.h"
#include "scene.h"

// Showcase: 3 dragons + 2 spheres on a grey plane, each different material
static Scene
build_scene_showcase(Arena* arena) {
    Scene s = {};

    // Materials
    s.num_mats = 7;
    s.mats = ArenaPush<Material>(arena, s.num_mats);
    s.mats[0] = {make_float3(0.5f, 0.48f, 0.45f), make_float3(0, 0, 0), MAT_DIFFUSE};          // grey plane
    s.mats[1] = {make_float3(1, 1, 1), make_float3(8 / 3.f, 7.5f / 3.f, 6 / 3.f), MAT_LIGHT};  // warm light
    s.mats[2] = {make_float3(0.1f, 0.6f, 0.15f), make_float3(0, 0, 0), MAT_PLASTIC};           // green plastic dragon
    // s.mats[3] = {make_float3(0.9f, 0.9f, 0.9f), make_float3(0,0,0), MAT_GLASS};        // glass dragon
    s.mats[3] = {make_float3(0.95f, 0.8f, 0.3f), make_float3(0, 0, 0), MAT_METAL};     // gold metal sphere
    s.mats[4] = {make_float3(0.6f, 0.45f, 0.35f), make_float3(0, 0, 0), MAT_DIFFUSE};  // red dragon
    s.mats[5] = {make_float3(1.0f, 1.0f, 1.0f), make_float3(0, 0, 0), MAT_GLASS};      // glass sphere
    // s.mats[5] = {make_float3(0.6f, 0.45f, 0.35f), make_float3(0,0,0), MAT_DIFFUSE};     // clay sphere
    s.mats[6] = {make_float3(1.0f, 1.0f, 1.0f), make_float3(0, 0, 0), MAT_GLASS};  // glass sphere

    // --- Meshes ---
    // 0: ground plane + light
    // 1: dragon (model-local)
    // 2: sphere (model-local)
    s.num_meshes = 3;
    s.meshes = ArenaPush<Mesh>(arena, s.num_meshes);
    memset(s.meshes, 0, s.num_meshes * sizeof(Mesh));

    // Mesh 0: ground plane + area light (world space, identity instance)
    {
        Mesh& m = s.meshes[0];
        m.tris = ArenaPush<Triangle>(arena, 4);
        m.num_tris = 0;
        // Ground
        add_quad(m.tris, m.num_tris, make_float3(-8, 0, 8), make_float3(14, 0, 8), make_float3(14, 0, -14),
                 make_float3(-8, 0, -14), 0);
        // Area light (facing down)
        add_quad(m.tris, m.num_tris, make_float3(1.0f, 5.0f, -1.0f), make_float3(1.0f, 5.0f, -5.0f),
                 make_float3(5.0f, 5.0f, -5.0f), make_float3(5.0f, 5.0f, -1.0f), 1);
    }

    // Mesh 1: dragon (model-local, untransformed)
    {
        Mesh& m = s.meshes[1];
        m.tris = nullptr;
        m.num_tris = 0;
        load_obj(arena, "models/dragon.obj", m.tris, m.num_tris, 0);  // mat_id 0 = placeholder
    }

    // Mesh 2: sphere (model-local, untransformed)
    {
        Mesh& m = s.meshes[2];
        m.tris = nullptr;
        m.num_tris = 0;
        load_obj(arena, "models/sphere.obj", m.tris, m.num_tris, 0);  // mat_id 0 = placeholder
    }

    // --- Instances (6 total) ---
    s.num_instances = 6;
    s.instances = ArenaPush<Scene::InstanceDesc>(arena, s.num_instances);

    // Instance 0: ground + light at identity
    s.instances[0].mesh_idx = 0;
    s.instances[0].model_to_world = mat4_identity();
    s.instances[0].mat_offset = 0;

    // Instance 1: mirror dragon (left)
    s.instances[1].mesh_idx = 1;
    s.instances[1].model_to_world = mat4_trs(make_float3(0.5f, 0.9f, -3.0f), 60.f, 3.0f);
    s.instances[1].mat_offset = 2;  // mat 0+2=2 → mirror

    // Instance 2: glass dragon (center)
    s.instances[2].mesh_idx = 1;
    s.instances[2].model_to_world = mat4_trs(make_float3(3.0f, 0.9f, -3.0f), 90.f, 3.0f);
    s.instances[2].mat_offset = 3;  // mat 0+3=3 → glass

    // Instance 3: red diffuse dragon (right)
    s.instances[3].mesh_idx = 1;
    s.instances[3].model_to_world = mat4_trs(make_float3(5.5f, 0.9f, -3.0f), 120.f, 3.0f);
    s.instances[3].mat_offset = 4;  // mat 0+4=4 → red diffuse

    // Instance 4: blue diffuse sphere (front left)
    s.instances[4].mesh_idx = 2;
    s.instances[4].model_to_world = mat4_trs(make_float3(1.5f, 0.27f, -0.5f), 0.f, 1.f / 3.f);
    s.instances[4].mat_offset = 5;  // mat 0+5=5 → blue

    // Instance 5: gold mirror sphere (front right)
    s.instances[5].mesh_idx = 2;
    s.instances[5].model_to_world = mat4_trs(make_float3(4.5f, 0.16f, -0.8f), 0.f, 1.f / 5.f);
    s.instances[5].mat_offset = 6;  // mat 0+6=6 → gold mirror

    // Camera
    s.cam.pos = make_float3(3.0f, 2.5f, 3.0f);
    s.cam.yaw = -0.05f;
    s.cam.pitch = -0.25f;
    s.cam.fov = DEFAULT_FOV_DEG * (float)M_PI / 180.0f;
    s.cam.aperture = 0;
    s.cam.focus_dist = DEFAULT_FOCUS_DIST;

    return s;
}
