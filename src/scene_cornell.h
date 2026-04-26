#pragma once
#include "constants.h"
#include "loader.h"
#include "scene.h"

// Cornell box with glass Stanford Dragon (instanced)
static Scene
build_scene_cornell(Arena* arena) {
    Scene s = {};

    // Materials
    s.num_mats = 10;
    s.mats = ArenaPush<Material>(arena, s.num_mats);
    s.mats[0] = {make_float3(0.73f, 0.73f, 0.73f), make_float3(0, 0, 0), MAT_DIFFUSE};  // white
    s.mats[1] = {make_float3(0.65f, 0.05f, 0.05f), make_float3(0, 0, 0), MAT_DIFFUSE};  // red
    s.mats[2] = {make_float3(0.12f, 0.45f, 0.15f), make_float3(0, 0, 0), MAT_DIFFUSE};  // green
    s.mats[3] = {make_float3(1, 1, 1), make_float3(17, 14, 10), MAT_LIGHT};             // warm light
    s.mats[4] = {make_float3(0.8f, 0.2f, 0.2f), make_float3(0, 0, 0), MAT_DIFFUSE};     // plastic
    s.mats[5] = {make_float3(0.9f, 0.9f, 0.9f), make_float3(0, 0, 0), MAT_GLASS};       // glass
    s.mats[6] = {make_float3(0.35f, 0.02f, 0.02f), make_float3(0, 0, 0), MAT_DIFFUSE};  // dark red
    s.mats[7] = {make_float3(0.06f, 0.25f, 0.08f), make_float3(0, 0, 0), MAT_DIFFUSE};  // dark green
    s.mats[8] = {make_float3(0.15f, 0.15f, 0.55f), make_float3(0, 0, 0), MAT_DIFFUSE};  // blue
    s.mats[9] = {make_float3(0.08f, 0.08f, 0.30f), make_float3(0, 0, 0), MAT_DIFFUSE};  // dark blue

    // --- Mesh 0: Cornell box geometry (in world space, identity transform) ---
    s.num_meshes = 2;
    s.meshes = ArenaPush<Mesh>(arena, s.num_meshes);
    memset(s.meshes, 0, s.num_meshes * sizeof(Mesh));

    Mesh& box_mesh = s.meshes[0];
    box_mesh.tris = ArenaPush<Triangle>(arena, 256);
    box_mesh.num_tris = 0;

    // Floor
    add_quad(box_mesh.tris, box_mesh.num_tris, make_float3(0, 0, 0), make_float3(5.55f, 0, 0),
             make_float3(5.55f, 0, -5.55f), make_float3(0, 0, -5.55f), 0);
    // Ceiling
    add_quad(box_mesh.tris, box_mesh.num_tris, make_float3(0, 4.48f, 0), make_float3(0, 4.48f, -5.55f),
             make_float3(5.55f, 4.48f, -5.55f), make_float3(5.55f, 4.48f, 0), 0);
    // Back wall (blue checker)
    add_checker_wall(box_mesh.tris, box_mesh.num_tris, make_float3(0, 0, -5.55f), make_float3(5.55f, 0, -5.55f),
                     make_float3(5.55f, 4.48f, -5.55f), make_float3(0, 4.48f, -5.55f), 8, 9, 4);
    // Left wall (red checker)
    add_checker_wall(box_mesh.tris, box_mesh.num_tris, make_float3(0, 0, 0), make_float3(0, 0, -5.55f),
                     make_float3(0, 4.48f, -5.55f), make_float3(0, 4.48f, 0), 1, 6, 4);
    // Right wall (green checker)
    add_checker_wall(box_mesh.tris, box_mesh.num_tris, make_float3(5.55f, 0, 0), make_float3(5.55f, 4.48f, 0),
                     make_float3(5.55f, 4.48f, -5.55f), make_float3(5.55f, 0, -5.55f), 2, 7, 4);
    // Light (normal faces down)
    add_quad(box_mesh.tris, box_mesh.num_tris, make_float3(2.13f, 4.47f, -2.27f), make_float3(2.13f, 4.47f, -3.32f),
             make_float3(3.43f, 4.47f, -3.32f), make_float3(3.43f, 4.47f, -2.27f), 3);

    // --- Mesh 1: Dragon (in model-local space, no transform applied) ---
    Mesh& dragon_mesh = s.meshes[1];
    dragon_mesh.num_tris = 0;
    dragon_mesh.tris = nullptr;
    load_obj(arena, "models/dragon.obj", dragon_mesh.tris, dragon_mesh.num_tris, 5);

    // --- Instances ---
    s.num_instances = 2;
    s.instances = ArenaPush<Scene::InstanceDesc>(arena, s.num_instances);

    // Instance 0: Cornell box at identity (already in world space)
    s.instances[0].mesh_idx = 0;
    s.instances[0].model_to_world = mat4_identity();
    s.instances[0].mat_offset = 0;

    // Instance 1: Dragon — scaled, rotated, translated into the box
    s.instances[1].mesh_idx = 1;
    s.instances[1].model_to_world = mat4_trs(make_float3(2.78f, 1.6f, -2.78f), 80.f, 4.0f);
    s.instances[1].mat_offset = 0;  // uses same material indices

    // Camera
    s.cam.pos = make_float3(2.78f, 1.72f, 2.0f);
    s.cam.yaw = 0;
    s.cam.pitch = 0;
    s.cam.fov = DEFAULT_FOV_DEG * (float)M_PI / 180.0f;
    s.cam.aperture = 0;
    s.cam.focus_dist = DEFAULT_FOCUS_DIST;

    return s;
}
