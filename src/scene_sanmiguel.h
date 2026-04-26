#pragma once
#include "scene.h"
#include "constants.h"
#include "loader.h"

// San Miguel courtyard
static Scene build_scene_sanmiguel(Arena *arena) {
    Scene s = {};

    // Materials: 0=grey diffuse, 1=sun light
    s.num_mats = 2;
    s.mats = ArenaPush<Material>(arena, s.num_mats);
    s.mats[0] = {make_float3(0.55f, 0.53f, 0.50f), make_float3(0,0,0), MAT_DIFFUSE};  // warm grey
    s.mats[1] = {make_float3(1, 0.95f, 0.8f), make_float3(300/300.f, 285/300.f, 225/300.f), MAT_LIGHT};  // sun

    // --- Single mesh: san miguel + light (all pre-transformed, world space) ---
    s.num_meshes = 1;
    s.meshes = ArenaPush<Mesh>(arena, s.num_meshes);
    memset(s.meshes, 0, s.num_meshes * sizeof(Mesh));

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

    // Merge into mesh 0
    Mesh &m = s.meshes[0];
    m.num_tris = num_mesh + num_light;
    m.tris = ArenaPush<Triangle>(arena, m.num_tris);
    memcpy(m.tris, mesh_tris, num_mesh * sizeof(Triangle));
    memcpy(m.tris + num_mesh, light_tris, num_light * sizeof(Triangle));

    // --- Instance: single mesh at identity ---
    s.num_instances = 1;
    s.instances = ArenaPush<Scene::InstanceDesc>(arena, s.num_instances);
    s.instances[0].mesh_idx = 0;
    s.instances[0].model_to_world = mat4_identity();
    s.instances[0].mat_offset = 0;

    // Camera: in the courtyard looking inward
    s.cam.pos = make_float3(2.78f, 0.5f, -1.5f);
    s.cam.yaw = -0.3f;
    s.cam.pitch = 0;
    s.cam.fov = DEFAULT_FOV_DEG * (float)M_PI / 180.0f;
    s.cam.aperture = 0;
    s.cam.focus_dist = DEFAULT_FOCUS_DIST;

    return s;
}
