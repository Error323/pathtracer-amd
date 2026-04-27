// Multiple Stanford dragons scattered across a plane at varied scales and orientations.
// Uses a single dragon mesh with many instances — each instance has its own transform and material.
static Scene
build_scene_dragons(Arena* arena) {
    Scene s = {};

    // Materials: [0] ground, [1] light, then 15 dragon materials covering all 5 BSDF types.
    s.num_mats = 17;
    s.mats = ArenaPush<Material>(arena, s.num_mats);
    s.mats[0]  = {make_float3(0.72f, 0.70f, 0.67f), make_float3(0, 0, 0), MAT_DIFFUSE};    // warm grey floor
    s.mats[1]  = {make_float3(1, 1, 1), make_float3(7.5f, 4.8f, 2.4f), MAT_LIGHT};         // warm tungsten light
    s.mats[2]  = {make_float3(0.999f, 0.999f, 0.999f), make_float3(0, 0, 0), MAT_MIRROR};  // pure mirror
    s.mats[3]  = {make_float3(0.95f, 0.75f, 0.28f), make_float3(0, 0, 0), MAT_METAL};      // gold
    s.mats[4]  = {make_float3(0.85f, 0.20f, 0.18f), make_float3(0, 0, 0), MAT_PLASTIC};    // red plastic
    s.mats[5]  = {make_float3(0.15f, 0.55f, 0.85f), make_float3(0, 0, 0), MAT_METAL};      // blue metal
    s.mats[6]  = {make_float3(0.10f, 0.60f, 0.20f), make_float3(0, 0, 0), MAT_DIFFUSE};    // green diffuse
    s.mats[7]  = {make_float3(0.92f, 0.92f, 0.94f), make_float3(0, 0, 0), MAT_GLASS};      // clear glass
    s.mats[8]  = {make_float3(0.88f, 0.50f, 0.28f), make_float3(0, 0, 0), MAT_METAL};      // copper
    s.mats[9]  = {make_float3(0.92f, 0.92f, 0.95f), make_float3(0, 0, 0), MAT_METAL};      // silver
    s.mats[10] = {make_float3(0.45f, 0.18f, 0.55f), make_float3(0, 0, 0), MAT_PLASTIC};    // purple plastic
    s.mats[11] = {make_float3(0.15f, 0.65f, 0.60f), make_float3(0, 0, 0), MAT_PLASTIC};    // teal plastic
    s.mats[12] = {make_float3(0.95f, 0.50f, 0.10f), make_float3(0, 0, 0), MAT_DIFFUSE};    // orange diffuse
    s.mats[13] = {make_float3(0.18f, 0.18f, 0.22f), make_float3(0, 0, 0), MAT_DIFFUSE};    // charcoal clay
    s.mats[14] = {make_float3(0.93f, 0.70f, 0.68f), make_float3(0, 0, 0), MAT_METAL};      // rose gold
    s.mats[15] = {make_float3(0.75f, 0.95f, 0.80f), make_float3(0, 0, 0), MAT_GLASS};      // green-tinted glass
    s.mats[16] = {make_float3(0.95f, 0.92f, 0.85f), make_float3(0, 0, 0), MAT_PLASTIC};    // ivory plastic

    // --- Meshes ---
    // 0: area light (world space, identity instance — build_area_lights reads mesh 0)
    // 1: dragon (model-local, shared by all dragon instances)
    // 2: backdrop cove (model-local, single instance — replaces the ground plane)
    s.num_meshes = 3;
    s.meshes = ArenaPush<Mesh>(arena, s.num_meshes);
    memset(s.meshes, 0, s.num_meshes * sizeof(Mesh));

    // Mesh 0: area light only (facing down, high and broad)
    {
        Mesh& m = s.meshes[0];
        m.tris = ArenaPush<Triangle>(arena, 2);
        m.num_tris = 0;
        add_quad(m.tris, m.num_tris, make_float3(-4.0f, 12.0f, 0.0f), make_float3(-4.0f, 12.0f, -8.0f),
                 make_float3(4.0f, 12.0f, -8.0f), make_float3(4.0f, 12.0f, 0.0f), 1);
    }

    // Mesh 1: dragon (untransformed, instanced many times)
    {
        Mesh& m = s.meshes[1];
        m.tris = nullptr;
        m.num_tris = 0;
        load_obj(arena, "models/dragon.obj", m.tris, m.num_tris, 0);
    }

    // Mesh 2: backdrop cove (model spans [-1,1] x [0,1] x [-1,0.9], normals face inward)
    {
        Mesh& m = s.meshes[2];
        m.tris = nullptr;
        m.num_tris = 0;
        load_obj(arena, "models/backdrop.obj", m.tris, m.num_tris, 0);  // mat_id 0 = grey
    }

    // --- Dragon instances ---
    // The dragon's local origin sits below its base; empirical y offset ≈ 0.275 * scale
    // (from scene_dragon: scale 4 → y 1.1; scene_showcase: scale 3 → y 0.9).
    struct DragonDesc {
        float3 pos_xz;   // x, z (y is derived from scale)
        f32 rot_deg;
        f32 scale;
        u32 mat_idx;     // index into s.mats (will become mat_offset)
    };
    DragonDesc descs[] = {
        // Hero — large glass centerpiece, mid-distance on the flat floor
        {{ 0.0f, 0.0f,  1.0f}, 150.f, 4.5f, 7},
        // Back row (z ∈ [-2.5, -1.5], all on flat floor)
        {{-5.5f, 0.0f, -1.5f},  60.f, 3.0f, 2},   // mirror, back-left
        {{ 5.5f, 0.0f, -1.5f}, 240.f, 2.8f, 6},   // green diffuse, back-right
        {{-3.0f, 0.0f, -2.5f}, 100.f, 2.4f, 13},  // charcoal clay, back centre-left
        {{ 3.0f, 0.0f, -2.5f}, 280.f, 1.7f, 14},  // rose gold, back centre-right
        {{-1.5f, 0.0f, -1.8f}, 330.f, 1.4f, 9},   // silver, behind hero-left
        {{ 1.8f, 0.0f, -1.5f},  15.f, 1.5f, 12},  // orange diffuse, behind hero-right
        // Mid row flanking the hero
        {{-3.8f, 0.0f,  2.0f}, 220.f, 2.2f, 4},   // red plastic, mid-left
        {{ 3.8f, 0.0f,  2.5f},  40.f, 2.5f, 3},   // gold, mid-right
        {{-5.0f, 0.0f,  1.0f},  75.f, 1.3f, 10},  // purple plastic, outer mid-left
        {{ 5.0f, 0.0f,  1.5f}, 125.f, 1.8f, 8},   // copper, outer mid-right
        // Foreground (closest to camera)
        {{-2.0f, 0.0f,  5.0f}, -45.f, 1.0f, 6},   // green diffuse, fg-left
        {{ 2.0f, 0.0f,  4.8f},  10.f, 1.2f, 5},   // blue metal, fg-right
        {{-3.0f, 0.0f,  4.7f}, 170.f, 0.7f, 3},   // small gold, outer fg-left
        {{ 3.0f, 0.0f,  4.5f},  95.f, 0.8f, 7},   // small glass, outer fg-right
        {{ 0.8f, 0.0f,  4.3f}, 310.f, 0.9f, 4},   // small red plastic, near-centre fg
        {{-1.0f, 0.0f,  5.5f}, 200.f, 0.6f, 11},  // teal plastic, closest to camera
    };
    s32 num_dragons = (s32)(sizeof(descs) / sizeof(descs[0]));

    s.num_instances = 2 + num_dragons;  // light + backdrop + dragons
    s.instances = ArenaPush<Scene::InstanceDesc>(arena, s.num_instances);

    // Instance 0: area light (identity, world space)
    s.instances[0].mesh_idx = 0;
    s.instances[0].model_to_world = mat4_identity();
    s.instances[0].mat_offset = 0;

    // Instance 1: backdrop cove. Scale 25 widens the cove so its side edges stay outside
    // the 35° vertical (~58° horizontal) camera frustum at the back wall distance.
    // Local model: x∈[-1,1], y∈[0,1], z∈[-1,0.9]. World after T=(0,0,-3), S=25:
    //   floor (flat) spans world z ∈ [-3, 19.5]; curved wall begins at world z = -3.
    // All dragons are placed at world z ≥ -2.5 so they sit on the flat section.
    s.instances[1].mesh_idx = 2;
    s.instances[1].model_to_world = mat4_trs(make_float3(0.0f, 0.0f, -3.0f), 0.f, 25.f);
    s.instances[1].mat_offset = 0;  // grey

    // Dragon instances — mat_offset shifts tri.mat_id (0) to the target material index.
    for (s32 i = 0; i < num_dragons; i++) {
        const DragonDesc& d = descs[i];
        f32 y = 0.275f * d.scale;
        Scene::InstanceDesc& inst = s.instances[2 + i];
        inst.mesh_idx = 1;
        inst.model_to_world = mat4_trs(make_float3(d.pos_xz.x, y, d.pos_xz.z), d.rot_deg, d.scale);
        inst.mat_offset = d.mat_idx;
    }

    // Camera: telephoto look (35° vertical → ~58° horizontal at 16:9), pulled back to z=11.
    // Pitch -0.18 rad points the horizon into the curved wall, so only backdrop is visible:
    //   - light (y=12, z=-4) sits at ~31° above camera, well above 7° frustum top
    //   - back wall top (y=25 at z=-28) sits at ~29° above camera
    //   - side edges (x=±25 at back-wall distance 39) fall outside ~22 unit half-width
    s.cam.pos = make_float3(0.0f, 3.0f, 11.0f);
    s.cam.yaw = 0.0f;
    s.cam.pitch = -0.18f;
    s.cam.fov = 35.0f * (f32)M_PI / 180.0f;
    s.cam.aperture = 0;
    s.cam.focus_dist = DEFAULT_FOCUS_DIST;

    return s;
}
