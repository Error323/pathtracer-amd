#pragma once
#include "constants.h"
#include "scene.h"

// Minimal test scene: ground plane + light quad, no OBJ loading
static Scene
build_scene_test(Arena* arena) {
    Scene s = {};

    s.num_mats = 2;
    s.mats = ArenaPush<Material>(arena, 2);
    s.mats[0] = {make_float3(0.5f, 0.5f, 0.5f), make_float3(0, 0, 0), MAT_DIFFUSE};
    s.mats[1] = {make_float3(1, 1, 1), make_float3(10, 10, 10), MAT_LIGHT};

    s.num_meshes = 1;
    s.meshes = ArenaPush<Mesh>(arena, 1);
    memset(s.meshes, 0, sizeof(Mesh));
    s.meshes[0].tris = ArenaPush<Triangle>(arena, 4);
    s.meshes[0].num_tris = 0;
    add_quad(s.meshes[0].tris, s.meshes[0].num_tris, make_float3(-10, 0, 10), make_float3(20, 0, 10),
             make_float3(20, 0, -20), make_float3(-10, 0, -20), 0);
    add_quad(s.meshes[0].tris, s.meshes[0].num_tris, make_float3(1, 5, -1), make_float3(1, 5, -3),
             make_float3(3, 5, -3), make_float3(3, 5, -1), 1);

    s.num_instances = 1;
    s.instances = ArenaPush<Scene::InstanceDesc>(arena, 1);
    s.instances[0] = {0, mat4_identity(), 0};
    s.cam = {};

    return s;
}
