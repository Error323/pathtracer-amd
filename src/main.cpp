// clang-format off
// ── System headers ──
#include <hip/hip_runtime.h>
#include <SDL3/SDL.h>
#include <OpenImageDenoise/oidn.hpp>
#include <cassert>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <sys/mman.h>
#include <unistd.h>

// ── Engine (dependency order: no file includes another) ──
#define USE_HW_RT
#include "platform_linux.h"
#include "math.h"
#include "arena.h"
#include "constants.h"
#include "scene.h"
#include "bvh.h"
#include "bvh_hw.h"
#include "loader.h"
#include "kernels/traverse_sw.hip"
#include "kernels/traverse_hw.hip"
#include "kernels/pathtrace.hip"
#include "kernels/debug.hip"
#include "kernels/test.hip"
#include "scene_cornell.h"
#include "scene_dragon.h"
#include "scene_sponza.h"
#include "scene_sanmiguel.h"
#include "scene_showcase.h"
#include "scene_test.h"
// clang-format on

#define HIP_CHECK(call)                                                                           \
    do {                                                                                          \
        hipError_t err = (call);                                                                  \
        if (err != hipSuccess) {                                                                  \
            fprintf(stderr, "HIP error %s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(err)); \
            exit(1);                                                                              \
        }                                                                                         \
    } while (0)

static int
run_tests(Instance* d_instances, int num_instances, Material* d_mats) {
    TestResult* d_results = nullptr;
    HIP_CHECK(hipMalloc(&d_results, NUM_TESTS * sizeof(TestResult)));
    test_kernel<<<1, NUM_TESTS>>>(d_instances, num_instances, d_mats, d_results, NUM_TESTS);
    HIP_CHECK(hipDeviceSynchronize());

    TestResult h_results[NUM_TESTS];
    HIP_CHECK(hipMemcpy(h_results, d_results, NUM_TESTS * sizeof(TestResult), hipMemcpyDeviceToHost));
    HIP_CHECK(hipFree(d_results));

    int failures = 0;
    for (int i = 0; i < NUM_TESTS; i++) {
        const TestResult& r = h_results[i];
        if (r.pass == 1) {
            printf("  [PASS] test %d\n", r.test_id);
        } else {
            printf("  [FAIL] test %d: expected=%f actual=%f\n", r.test_id, r.expected, r.actual);
            failures++;
        }
    }
    printf("Tests: %d/%d passed\n", NUM_TESTS - failures, NUM_TESTS);
    return failures;
}

int
main(int argc, char** argv) {
    bool test_mode = false;
    for (int i = 1; i < argc; i++)
        if (strcmp(argv[i], "--test") == 0) test_mode = true;

    constexpr int WIDTH = 1920;
    constexpr int HEIGHT = 1080;

    // --- SDL3 init ---
    if (!SDL_Init(SDL_INIT_VIDEO)) {
        fprintf(stderr, "SDL_Init failed: %s\n", SDL_GetError());
        return 1;
    }

    SDL_Window* window = SDL_CreateWindow("RDNA3 Path Tracer", WIDTH, HEIGHT, 0);
    if (!window) {
        fprintf(stderr, "SDL_CreateWindow failed: %s\n", SDL_GetError());
        return 1;
    }

    SDL_Renderer* renderer = SDL_CreateRenderer(window, NULL);
    if (!renderer) {
        fprintf(stderr, "SDL_CreateRenderer failed: %s\n", SDL_GetError());
        return 1;
    }

    SDL_Texture* texture =
        SDL_CreateTexture(renderer, SDL_PIXELFORMAT_ABGR8888, SDL_TEXTUREACCESS_STREAMING, WIDTH, HEIGHT);
    if (!texture) {
        fprintf(stderr, "SDL_CreateTexture failed: %s\n", SDL_GetError());
        return 1;
    }

    // --- Memory arenas ---
    Arena* permanent = ArenaAlloc(MiB(16), KiB(64));  // framebuffer, lives until exit
    Arena* scratch = ArenaAlloc(GiB(8), MiB(4));      // scene + BVH data, freed after GPU upload

    // --- Build scene ---
    Scene scene;
    if (test_mode) {
        scene = build_scene_test(scratch);
    } else {
        // scene = build_scene_cornell(scratch);
        // scene = build_scene_dragon(scratch);
        // scene = build_scene_sponza(scratch);
        // scene = build_scene_sanmiguel(scratch);
        scene = build_scene_showcase(scratch);
    }

    printf("Scene: %d meshes, %d instances, %d materials\n", scene.num_meshes, scene.num_instances, scene.num_mats);

    // --- Build BVH per mesh and upload ---
    for (int mi = 0; mi < scene.num_meshes; mi++) {
        Mesh& m = scene.meshes[mi];
        printf("  Mesh %d: building BVH for %d tris...\n", mi, m.num_tris);
        fflush(stdout);
        BVHNode* sw_nodes = nullptr;
        int num_sw = 0;
        build_bvh(scratch, m.tris, m.num_tris, sw_nodes, num_sw);
        printf("  Mesh %d: SW BVH done (%d nodes), building HW BVH...\n", mi, num_sw);
        fflush(stdout);
        HWBvh hw = build_hw_bvh(scratch, sw_nodes, num_sw, m.tris, m.num_tris);
        m.hw_bvh_data = hw.data;
        m.hw_bvh_size = hw.size;
        m.hw_root_ptr = hw.root_ptr;

        // Upload triangles and HW BVH to GPU
        printf("  Mesh %d: uploading %d tris + %zu bytes BVH to GPU...\n", mi, m.num_tris, hw.size);
        fflush(stdout);
        HIP_CHECK(hipMalloc(&m.d_tris, m.num_tris * sizeof(Triangle)));
        printf("  Mesh %d: d_tris allocated\n", mi);
        fflush(stdout);
        HIP_CHECK(hipMalloc(&m.d_hw_bvh, hw.size));
        printf("  Mesh %d: d_hw_bvh allocated\n", mi);
        fflush(stdout);
        printf("  Mesh %d: hipMemcpy tris (src=%p, dst=%p, %zu bytes)...\n", mi, (void*)m.tris, (void*)m.d_tris,
               m.num_tris * sizeof(Triangle));
        fflush(stdout);
        HIP_CHECK(hipMemcpy(m.d_tris, m.tris, m.num_tris * sizeof(Triangle), hipMemcpyHostToDevice));
        printf("  Mesh %d: tris copied\n", mi);
        fflush(stdout);
        HIP_CHECK(hipMemcpy(m.d_hw_bvh, hw.data, hw.size, hipMemcpyHostToDevice));
        printf("  Mesh %d: BVH copied\n", mi);
        fflush(stdout);

        // Build BVH resource descriptor
        printf("  Mesh %d: building descriptor (d_hw_bvh=%p)...\n", mi, (void*)m.d_hw_bvh);
        fflush(stdout);
        uint64_t gpu_addr = (uint64_t)(uintptr_t)m.d_hw_bvh;
        uint64_t size_m1 = (hw.size / 8) - 1;
        printf("  Mesh %d: gpu_addr=0x%llx size_m1=%llu\n", mi, (unsigned long long)gpu_addr,
               (unsigned long long)size_m1);
        fflush(stdout);
        uint32_t desc_raw[4];
        make_bvh_descriptor(gpu_addr, size_m1, desc_raw);
        printf("  Mesh %d: descriptor built\n", mi);
        fflush(stdout);
        memcpy(m.hw_desc_raw, desc_raw, sizeof(desc_raw));
        printf("  Mesh %d: hw_desc assigned\n", mi);
        fflush(stdout);

        printf("  Mesh %d: %d tris, BVH %zu bytes\n", mi, m.num_tris, hw.size);
    }

    // --- Build area lights (from mesh 0, which contains world-space ground+light) ---
    AreaLight* h_lights = nullptr;
    int num_lights = 0;
    if (scene.num_meshes > 0) {
        Mesh& m0 = scene.meshes[0];
        build_area_lights(scratch, m0.tris, m0.num_tris, scene.mats, h_lights, num_lights);
    }

    // Upload lights
    AreaLight* d_lights = nullptr;
    if (num_lights > 0) {
        HIP_CHECK(hipMalloc(&d_lights, num_lights * sizeof(AreaLight)));
        HIP_CHECK(hipMemcpy(d_lights, h_lights, num_lights * sizeof(AreaLight), hipMemcpyHostToDevice));
    }

    // --- Build GPU instance array ---
    Instance* h_instances = ArenaPush<Instance>(scratch, scene.num_instances);
    for (int ii = 0; ii < scene.num_instances; ii++) {
        const Scene::InstanceDesc& desc = scene.instances[ii];
        Mesh& m = scene.meshes[desc.mesh_idx];
        Instance& inst = h_instances[ii];
        inst.model_to_world = desc.model_to_world;
        inst.world_to_model = mat4_inverse(desc.model_to_world);
        inst.bvh_desc = make_uint4(m.hw_desc_raw[0], m.hw_desc_raw[1], m.hw_desc_raw[2], m.hw_desc_raw[3]);
        inst.bvh_root = m.hw_root_ptr;
        inst.mat_offset = desc.mat_offset;
        inst.d_tris = m.d_tris;  // GPU pointer
    }

    Instance* d_instances = nullptr;
    HIP_CHECK(hipMalloc(&d_instances, scene.num_instances * sizeof(Instance)));
    HIP_CHECK(hipMemcpy(d_instances, h_instances, scene.num_instances * sizeof(Instance), hipMemcpyHostToDevice));
    int num_instances = scene.num_instances;

    // Upload materials
    Material* d_mats = nullptr;
    HIP_CHECK(hipMalloc(&d_mats, scene.num_mats * sizeof(Material)));
    HIP_CHECK(hipMemcpy(d_mats, scene.mats, scene.num_mats * sizeof(Material), hipMemcpyHostToDevice));

    if (test_mode) {
        int failures = run_tests(d_instances, num_instances, d_mats);
        return failures > 0;
    }

    // Save GPU pointers before freeing arena (scene.meshes lives in scratch)
    int num_meshes = scene.num_meshes;
    struct {
        Triangle* d_tris;
        uint8_t* d_hw_bvh;
    } mesh_gpu[16];
    for (int mi = 0; mi < num_meshes && mi < 16; mi++) {
        mesh_gpu[mi].d_tris = scene.meshes[mi].d_tris;
        mesh_gpu[mi].d_hw_bvh = scene.meshes[mi].d_hw_bvh;
    }
    printf("Memory: scratch committed %lld MiB\n", (long long)(scratch->current->committed / MiB(1)));
    ArenaFree(scratch);

    // --- Framebuffer + accumulation buffer ---
    uint32_t* d_framebuffer = nullptr;
    float4* d_accum = nullptr;
    uint32_t* h_framebuffer = ArenaPush<uint32_t>(permanent, WIDTH * HEIGHT);
    printf("Memory: permanent committed %lld MiB\n", (long long)(permanent->current->committed / MiB(1)));
    HIP_CHECK(hipMalloc(&d_framebuffer, WIDTH * HEIGHT * sizeof(uint32_t)));
    HIP_CHECK(hipMalloc(&d_accum, WIDTH * HEIGHT * sizeof(float4)));
    HIP_CHECK(hipMemset(d_accum, 0, WIDTH * HEIGHT * sizeof(float4)));

    // --- Denoiser aux buffers (GPU) ---
    float3 *d_albedo = nullptr, *d_normal = nullptr;
    HIP_CHECK(hipMalloc(&d_albedo, WIDTH * HEIGHT * sizeof(float3)));
    HIP_CHECK(hipMalloc(&d_normal, WIDTH * HEIGHT * sizeof(float3)));

    // --- OIDN (HIP backend — match benchmark: Device storage, simple device creation) ---
    oidn::DeviceRef oidn_device = oidn::newDevice(oidn::DeviceType::HIP);
    oidn_device.commit();
    printf("OIDN device type: %d (1=CPU, 4=HIP)\n", oidn_device.get<int>("type"));
    const size_t oidn_buf_size = (size_t)WIDTH * HEIGHT * 3 * sizeof(float);
    oidn::BufferRef oidn_color = oidn_device.newBuffer(oidn_buf_size, oidn::Storage::Device);
    oidn::BufferRef oidn_albedo = oidn_device.newBuffer(oidn_buf_size, oidn::Storage::Device);
    oidn::BufferRef oidn_normal = oidn_device.newBuffer(oidn_buf_size, oidn::Storage::Device);
    oidn::BufferRef oidn_output = oidn_device.newBuffer(oidn_buf_size, oidn::Storage::Device);
    oidn::FilterRef oidn_filter = oidn_device.newFilter("RT");
    oidn_filter.setImage("color", oidn_color, oidn::Format::Float3, WIDTH, HEIGHT);
    oidn_filter.setImage("albedo", oidn_albedo, oidn::Format::Float3, WIDTH, HEIGHT);
    oidn_filter.setImage("normal", oidn_normal, oidn::Format::Float3, WIDTH, HEIGHT);
    oidn_filter.setImage("output", oidn_output, oidn::Format::Float3, WIDTH, HEIGHT);
    oidn_filter.set("hdr", true);
    oidn_filter.set("cleanAux", true);  // albedo/normal are noise-free first-hit data
    oidn_filter.commit();
    // Warmup: first execute triggers JIT compilation of HIP kernels
    oidn_filter.executeAsync();
    oidn_device.sync();
    oidn_filter.executeAsync();
    oidn_device.sync();
    printf("OIDN warmup done\n");
    bool denoiser_active = false;

    // --- Stats counters ---
    uint32_t *d_box_hits = nullptr, *d_tri_hits = nullptr;
    HIP_CHECK(hipMalloc(&d_box_hits, sizeof(uint32_t)));
    HIP_CHECK(hipMalloc(&d_tri_hits, sizeof(uint32_t)));
    uint32_t h_box_hits = 0, h_tri_hits = 0;
    float avg_ms = 0.f, avg_box = 0.f, avg_tri = 0.f;
    constexpr float EMA_ALPHA = 0.2f;
    bool show_debug = true;
    int debug_mode = 0;  // 0=off, 1=BVH heatmap, 2=normals

    // --- Camera ---
    Camera cam = scene.cam;
    Camera prev_cam = cam;

    // --- Input state ---
    bool keys[SDL_SCANCODE_COUNT] = {};
    bool mouse_captured = false;
    float move_speed = 3.0f;
    float look_speed = 0.003f;
    int frame = 0;

    // --- Main loop ---
    bool running = true;
    uint64_t last_ticks = SDL_GetTicksNS();

    while (running) {
        uint64_t now = SDL_GetTicksNS();
        float dt = (now - last_ticks) / 1e9f;
        last_ticks = now;

        SDL_Event ev;
        while (SDL_PollEvent(&ev)) {
            switch (ev.type) {
                case SDL_EVENT_QUIT:
                    running = false;
                    break;
                case SDL_EVENT_KEY_DOWN:
                    if (ev.key.scancode == SDL_SCANCODE_ESCAPE) {
                        if (mouse_captured) {
                            SDL_SetWindowRelativeMouseMode(window, false);
                            mouse_captured = false;
                        } else {
                            running = false;
                        }
                    }
                    if (ev.key.scancode == SDL_SCANCODE_F1) show_debug = !show_debug;
                    if (ev.key.scancode == SDL_SCANCODE_N) {
                        denoiser_active = !denoiser_active;
                        printf("Denoiser %s\n", denoiser_active ? "ON" : "OFF");
                    }
                    if (ev.key.scancode == SDL_SCANCODE_F2) {
                        cam.aperture = cam.aperture > 0.f ? 0.f : 0.05f;
                        printf("DOF %s (aperture=%.3f, focus=%.1f)\n", cam.aperture > 0.f ? "ON" : "OFF", cam.aperture,
                               cam.focus_dist);
                    }
                    if (ev.key.scancode == SDL_SCANCODE_R) cam = scene.cam;
                    if (ev.key.scancode >= SDL_SCANCODE_1 && ev.key.scancode <= SDL_SCANCODE_9) {
                        int mode = ev.key.scancode - SDL_SCANCODE_1 + 1;
                        debug_mode = (debug_mode == mode) ? 0 : mode;
                        const char* names[] = {"off",   "BVH heatmap", "overdraw", "normals",
                                               "depth", "wireframe",   "checker"};
                        printf("Debug: %s\n", debug_mode < 7 ? names[debug_mode] : "unknown");
                    }
                    keys[ev.key.scancode] = true;
                    break;
                case SDL_EVENT_KEY_UP:
                    keys[ev.key.scancode] = false;
                    break;
                case SDL_EVENT_MOUSE_BUTTON_DOWN:
                    if (!mouse_captured) {
                        SDL_SetWindowRelativeMouseMode(window, true);
                        mouse_captured = true;
                    }
                    break;
                case SDL_EVENT_MOUSE_MOTION:
                    if (mouse_captured) {
                        float ls = keys[SDL_SCANCODE_LCTRL] ? look_speed * 0.1f : look_speed;
                        cam.yaw += ev.motion.xrel * ls;
                        cam.pitch -= ev.motion.yrel * ls;
                        if (cam.pitch > 1.5f) cam.pitch = 1.5f;
                        if (cam.pitch < -1.5f) cam.pitch = -1.5f;
                    }
                    break;
            }
        }

        // Camera movement
        float3 fwd, right, up;
        cam.get_axes(fwd, right, up);
        float3 move = make_float3(0, 0, 0);
        if (keys[SDL_SCANCODE_W]) move = move + fwd;
        if (keys[SDL_SCANCODE_S]) move = move - fwd;
        if (keys[SDL_SCANCODE_A]) move = move - right;
        if (keys[SDL_SCANCODE_D]) move = move + right;
        if (keys[SDL_SCANCODE_SPACE]) move = move + make_float3(0, 1, 0);
        if (keys[SDL_SCANCODE_LSHIFT]) move = move - make_float3(0, 1, 0);
        float len2 = dot(move, move);
        if (len2 > 0) {
            float ms = keys[SDL_SCANCODE_LCTRL] ? move_speed * 0.1f : move_speed;
            move = move * (ms * dt / sqrtf(len2));
            cam.pos = cam.pos + move;
        }

        // Reset accumulation if camera moved
        bool cam_moved = (cam.pos.x != prev_cam.pos.x || cam.pos.y != prev_cam.pos.y || cam.pos.z != prev_cam.pos.z ||
                          cam.yaw != prev_cam.yaw || cam.pitch != prev_cam.pitch || cam.aperture != prev_cam.aperture ||
                          cam.focus_dist != prev_cam.focus_dist);
        if (cam_moved) {
            HIP_CHECK(hipMemset(d_accum, 0, WIDTH * HEIGHT * sizeof(float4)));
            frame = 0;
            prev_cam = cam;
        }

        // Render
        HIP_CHECK(hipMemset(d_box_hits, 0, sizeof(uint32_t)));
        HIP_CHECK(hipMemset(d_tri_hits, 0, sizeof(uint32_t)));
        dim3 block(16, 16);
        dim3 grid((WIDTH + block.x - 1) / block.x, (HEIGHT + block.y - 1) / block.y);
        switch (debug_mode) {
            case 1:
                debug_bvh_kernel<<<grid, block>>>(d_framebuffer, WIDTH, HEIGHT, cam, d_instances, num_instances);
                break;
            case 2:
                debug_overdraw_kernel<<<grid, block>>>(d_framebuffer, WIDTH, HEIGHT, cam, d_instances, num_instances);
                break;
            case 3:
                debug_normal_kernel<<<grid, block>>>(d_framebuffer, WIDTH, HEIGHT, cam, d_instances, num_instances);
                break;
            case 4:
                debug_depth_kernel<<<grid, block>>>(d_framebuffer, WIDTH, HEIGHT, cam, d_instances, num_instances);
                break;
            case 5:
                debug_wireframe_kernel<<<grid, block>>>(d_framebuffer, WIDTH, HEIGHT, cam, d_instances, num_instances);
                break;
            case 6:
                debug_checker_kernel<<<grid, block>>>(d_framebuffer, WIDTH, HEIGHT, cam, d_instances, num_instances);
                break;
            default:
                pathtrace_kernel<<<grid, block>>>(d_accum, d_framebuffer, WIDTH, HEIGHT, frame, cam, d_mats,
                                                  d_instances, num_instances, d_lights, num_lights, d_albedo, d_normal,
                                                  d_box_hits, d_tri_hits, denoiser_active ? 4 : 8);
                break;
        }
        HIP_CHECK(hipDeviceSynchronize());
        if (show_debug) {
            HIP_CHECK(hipMemcpy(&h_box_hits, d_box_hits, sizeof(uint32_t), hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(&h_tri_hits, d_tri_hits, sizeof(uint32_t), hipMemcpyDeviceToHost));
        }
        float ms = dt * 1000.0f;
        avg_ms = avg_ms * (1.f - EMA_ALPHA) + ms * EMA_ALPHA;
        avg_box = avg_box * (1.f - EMA_ALPHA) + (float)h_box_hits * EMA_ALPHA;
        avg_tri = avg_tri * (1.f - EMA_ALPHA) + (float)h_tri_hits * EMA_ALPHA;
        frame++;

        if (denoiser_active) {
            int n = WIDTH * HEIGHT;
            pack_color_kernel<<<(n + 255) / 256, 256>>>(d_accum, (float3*)oidn_color.getData(), n);
            HIP_CHECK(hipMemcpy(oidn_albedo.getData(), d_albedo, oidn_buf_size, hipMemcpyDeviceToDevice));
            HIP_CHECK(hipMemcpy(oidn_normal.getData(), d_normal, oidn_buf_size, hipMemcpyDeviceToDevice));
            oidn_filter.executeAsync();
            oidn_device.sync();
            const char* oidn_err = nullptr;
            if (oidn_device.getError(oidn_err) != oidn::Error::None) fprintf(stderr, "OIDN: %s\n", oidn_err);
            tonemap_kernel<<<(n + 255) / 256, 256>>>((const float3*)oidn_output.getData(), d_framebuffer, n);
        }

        // Copy to host and display
        HIP_CHECK(hipMemcpy(h_framebuffer, d_framebuffer, WIDTH * HEIGHT * sizeof(uint32_t), hipMemcpyDeviceToHost));

        // Save PPM on 'P' keypress (or first frame if -dump flag ever added)
        if (keys[SDL_SCANCODE_P]) {
            FILE* f = fopen("frame.ppm", "wb");
            if (f) {
                fprintf(f, "P6\n%d %d\n255\n", WIDTH, HEIGHT);
                for (int i = 0; i < WIDTH * HEIGHT; i++) {
                    uint32_t px = h_framebuffer[i];
                    uint8_t rgb[3] = {(uint8_t)(px & 0xFF), (uint8_t)((px >> 8) & 0xFF), (uint8_t)((px >> 16) & 0xFF)};
                    fwrite(rgb, 1, 3, f);
                }
                fclose(f);
                printf("Saved frame.ppm (%d spp)\n", frame);
            }
        }

        SDL_UpdateTexture(texture, NULL, h_framebuffer, WIDTH * sizeof(uint32_t));
        SDL_RenderTexture(renderer, texture, NULL, NULL);

        if (show_debug) {
            char line[128];
            SDL_SetRenderDrawColor(renderer, 255, 255, 255, 255);
            snprintf(line, sizeof(line), "spp:       %d", frame);
            SDL_RenderDebugText(renderer, 10, 10, line);
            snprintf(line, sizeof(line), "ms/frame:  %.1f", avg_ms);
            SDL_RenderDebugText(renderer, 10, 26, line);
            snprintf(line, sizeof(line), "box hits:  %.0f", avg_box);
            SDL_RenderDebugText(renderer, 10, 42, line);
            snprintf(line, sizeof(line), "tri hits:  %.0f", avg_tri);
            SDL_RenderDebugText(renderer, 10, 58, line);
            snprintf(line, sizeof(line), "cam pos:   %.2f %.2f %.2f", cam.pos.x, cam.pos.y, cam.pos.z);
            SDL_RenderDebugText(renderer, 10, 74, line);
        }

        SDL_RenderPresent(renderer);
    }

    // Cleanup
    ArenaFree(permanent);
    HIP_CHECK(hipFree(d_framebuffer));
    HIP_CHECK(hipFree(d_accum));
    HIP_CHECK(hipFree(d_box_hits));
    HIP_CHECK(hipFree(d_tri_hits));
    HIP_CHECK(hipFree(d_albedo));
    HIP_CHECK(hipFree(d_normal));
    for (int mi = 0; mi < num_meshes; mi++) {
        HIP_CHECK(hipFree(mesh_gpu[mi].d_tris));
        HIP_CHECK(hipFree(mesh_gpu[mi].d_hw_bvh));
    }
    HIP_CHECK(hipFree(d_instances));
    HIP_CHECK(hipFree(d_mats));
    if (d_lights) HIP_CHECK(hipFree(d_lights));
    SDL_DestroyTexture(texture);
    SDL_DestroyRenderer(renderer);
    SDL_DestroyWindow(window);
    SDL_Quit();
    return 0;
}
