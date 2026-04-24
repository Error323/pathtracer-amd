#include <hip/hip_runtime.h>
#include <SDL3/SDL.h>
#include <OpenImageDenoise/oidn.hpp>
#include <cstdio>
#include <cstdint>
#include <cmath>

#define USE_HW_RT

#include "arena.h"
#include "math.h"
#include "scene.h"
#include "bvh.h"
#include "bvh_hw.h"
#include "loader.h"
#include "kernels/pathtrace.hip"

#define HIP_CHECK(call) do {                                       \
    hipError_t err = (call);                                       \
    if (err != hipSuccess) {                                       \
        fprintf(stderr, "HIP error %s:%d: %s\n",                  \
                __FILE__, __LINE__, hipGetErrorString(err));        \
        exit(1);                                                   \
    }                                                              \
} while(0)

int main(int /*argc*/, char ** /*argv*/) {
    constexpr int WIDTH = 1280;
    constexpr int HEIGHT = 720;

    // --- SDL3 init ---
    if (!SDL_Init(SDL_INIT_VIDEO)) {
        fprintf(stderr, "SDL_Init failed: %s\n", SDL_GetError());
        return 1;
    }

    SDL_Window *window = SDL_CreateWindow("RDNA3 Path Tracer", WIDTH, HEIGHT, 0);
    if (!window) {
        fprintf(stderr, "SDL_CreateWindow failed: %s\n", SDL_GetError());
        return 1;
    }

    SDL_Renderer *renderer = SDL_CreateRenderer(window, NULL);
    if (!renderer) {
        fprintf(stderr, "SDL_CreateRenderer failed: %s\n", SDL_GetError());
        return 1;
    }

    SDL_Texture *texture = SDL_CreateTexture(renderer,
        SDL_PIXELFORMAT_ABGR8888, SDL_TEXTUREACCESS_STREAMING, WIDTH, HEIGHT);
    if (!texture) {
        fprintf(stderr, "SDL_CreateTexture failed: %s\n", SDL_GetError());
        return 1;
    }

    // --- Memory arenas ---
    Arena *permanent = ArenaAlloc(MiB(16), KiB(64));   // framebuffer, lives until exit
    Arena *scratch   = ArenaAlloc(GiB(1),  MiB(4));    // scene + BVH data, freed after GPU upload

    // --- Build scene ---
    Triangle *box_tris = nullptr;
    Material *h_mats = nullptr;
    int num_box_tris = 0, num_mats = 0;
    build_cornell_box(scratch, box_tris, num_box_tris, h_mats, num_mats);

    // Glass dragon
    Triangle *dragon_tris = nullptr;
    int num_dragon_tris = 0;
    load_obj(scratch, "models/dragon.obj", dragon_tris, num_dragon_tris, 5);
    // Rotate 80° around Y, scale 4x, center in box, lift slightly above floor
    transform_obj(dragon_tris, num_dragon_tris, 4.0f, make_float3(2.78f, 1.6f, -2.78f), 80.f);

    int num_tris = num_box_tris + num_dragon_tris;
    Triangle *h_tris = ArenaPush<Triangle>(scratch, num_tris);
    memcpy(h_tris, box_tris, num_box_tris * sizeof(Triangle));
    memcpy(h_tris + num_box_tris, dragon_tris, num_dragon_tris * sizeof(Triangle));

    printf("Scene: %d triangles, %d materials\n", num_tris, num_mats);

    // --- Build area lights for NEE ---
    AreaLight *h_lights = nullptr;
    int num_lights = 0;
    build_area_lights(scratch, h_tris, num_tris, h_mats, h_lights, num_lights);

    // --- Build software BVH (used for HW BVH construction; nodes not needed at runtime) ---
    BVHNode *h_nodes = nullptr;
    int num_nodes = 0;
    build_bvh(scratch, h_tris, num_tris, h_nodes, num_nodes);
    printf("BVH: %d nodes\n", num_nodes);

#ifdef USE_HW_RT
    // --- Build hardware BVH ---
    HWBvh h_hw_bvh = build_hw_bvh(scratch, h_nodes, num_nodes, h_tris, num_tris);

    // Debug: dump root box node and first triangle node
    {
        HWBoxNode *root = (HWBoxNode *)h_hw_bvh.data;
        printf("Root box node (bi=0):\n");
        printf("  child[0]=0x%08x child[1]=0x%08x child[2]=0x%08x child[3]=0x%08x\n",
               root->child[0], root->child[1], root->child[2], root->child[3]);
        printf("  bbox[0] min=(%g,%g,%g) max=(%g,%g,%g)\n",
               root->bbox[0][0][0], root->bbox[0][0][1], root->bbox[0][0][2],
               root->bbox[0][1][0], root->bbox[0][1][1], root->bbox[0][1][2]);
        printf("  bbox[1] min=(%g,%g,%g) max=(%g,%g,%g)\n",
               root->bbox[1][0][0], root->bbox[1][0][1], root->bbox[1][0][2],
               root->bbox[1][1][0], root->bbox[1][1][1], root->bbox[1][1][2]);

        int n_internal = h_hw_bvh.num_box;
        HWTriNode *tri0 = (HWTriNode *)(h_hw_bvh.data + n_internal * 128);
        printf("Triangle node 0 (byte off=%d):\n", n_internal * 128);
        printf("  v0=(%g,%g,%g) v1=(%g,%g,%g) v2=(%g,%g,%g) tri_id=%u\n",
               tri0->v0[0], tri0->v0[1], tri0->v0[2],
               tri0->v1[0], tri0->v1[1], tri0->v1[2],
               tri0->v2[0], tri0->v2[1], tri0->v2[2],
               tri0->tri_id);
    }

    // --- Upload to GPU ---
    Triangle *d_tris = nullptr;
    Material *d_mats = nullptr;
    BVHNode  *d_nodes = nullptr;  // not used at runtime in HW RT mode, but keep for now
    uint8_t  *d_hw_bvh = nullptr;
    AreaLight *d_lights = nullptr;
    HIP_CHECK(hipMalloc(&d_tris,   num_tris * sizeof(Triangle)));
    HIP_CHECK(hipMalloc(&d_mats,   num_mats * sizeof(Material)));
    HIP_CHECK(hipMalloc(&d_nodes,  num_nodes * sizeof(BVHNode)));
    HIP_CHECK(hipMalloc(&d_hw_bvh, h_hw_bvh.size));
    HIP_CHECK(hipMalloc(&d_lights, num_lights * sizeof(AreaLight)));
    HIP_CHECK(hipMemcpy(d_tris,   h_tris,          num_tris  * sizeof(Triangle),   hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_mats,   h_mats,          num_mats  * sizeof(Material),   hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_nodes,  h_nodes,         num_nodes * sizeof(BVHNode),    hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_hw_bvh, h_hw_bvh.data,  h_hw_bvh.size,                  hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_lights, h_lights,        num_lights * sizeof(AreaLight),  hipMemcpyHostToDevice));

    // Build resource descriptor using GPU address of BVH buffer
    uint64_t bvh_gpu_addr = (uint64_t)(uintptr_t)d_hw_bvh;
    // Size field = number of 8-byte units in the BVH buffer minus 1.
    // Using count of BVH nodes was wrong: triangle node ptrs (min 499) all
    // exceeded the old value (62), causing the hardware to reject every hit.
    uint64_t num_nodes_m1 = (h_hw_bvh.size / 8) - 1;
    uint32_t hw_desc_raw[4];
    make_bvh_descriptor(bvh_gpu_addr, num_nodes_m1, hw_desc_raw);
    uint4 hw_desc = make_uint4(hw_desc_raw[0], hw_desc_raw[1], hw_desc_raw[2], hw_desc_raw[3]);
    uint32_t hw_root_ptr = h_hw_bvh.root_ptr;
    printf("HW BVH: gpu_addr=0x%llx root_ptr=0x%x size=%zu bytes\n",
           (unsigned long long)bvh_gpu_addr, hw_root_ptr, h_hw_bvh.size);
    (void)h_hw_bvh.stats;  // available for future overlay use
    ArenaFree(scratch);  // all CPU-side scene + BVH data released at once
#else
    // --- Upload to GPU ---
    Triangle *d_tris = nullptr;
    Material *d_mats = nullptr;
    BVHNode  *d_nodes = nullptr;
    HIP_CHECK(hipMalloc(&d_tris,  num_tris  * sizeof(Triangle)));
    HIP_CHECK(hipMalloc(&d_mats,  num_mats  * sizeof(Material)));
    HIP_CHECK(hipMalloc(&d_nodes, num_nodes * sizeof(BVHNode)));
    HIP_CHECK(hipMemcpy(d_tris,  h_tris,  num_tris  * sizeof(Triangle), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_mats,  h_mats,  num_mats  * sizeof(Material), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_nodes, h_nodes, num_nodes * sizeof(BVHNode),  hipMemcpyHostToDevice));
#endif

    // --- Framebuffer + accumulation buffer ---
    uint32_t *d_framebuffer = nullptr;
    float4   *d_accum = nullptr;
    uint32_t *h_framebuffer = ArenaPush<uint32_t>(permanent, WIDTH * HEIGHT);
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
    oidn::BufferRef oidn_color  = oidn_device.newBuffer(oidn_buf_size, oidn::Storage::Device);
    oidn::BufferRef oidn_albedo = oidn_device.newBuffer(oidn_buf_size, oidn::Storage::Device);
    oidn::BufferRef oidn_normal = oidn_device.newBuffer(oidn_buf_size, oidn::Storage::Device);
    oidn::BufferRef oidn_output = oidn_device.newBuffer(oidn_buf_size, oidn::Storage::Device);
    oidn::FilterRef oidn_filter = oidn_device.newFilter("RT");
    oidn_filter.setImage("color",  oidn_color,  oidn::Format::Float3, WIDTH, HEIGHT);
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

    // --- Camera ---
    Camera cam = {};
    cam.pos = make_float3(2.78f, 1.72f, 2.0f);
    cam.yaw = 0;
    cam.pitch = 0;
    cam.fov = 60.0f * M_PI / 180.0f;
    cam.aperture = 0.f;       // pinhole by default
    cam.focus_dist = 5.0f;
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
                if (ev.key.scancode == SDL_SCANCODE_F1)
                    show_debug = !show_debug;
                if (ev.key.scancode == SDL_SCANCODE_N) {
                    denoiser_active = !denoiser_active;
                    printf("Denoiser %s\n", denoiser_active ? "ON" : "OFF");
                }
                if (ev.key.scancode == SDL_SCANCODE_F2) {
                    cam.aperture = cam.aperture > 0.f ? 0.f : 0.05f;
                    printf("DOF %s (aperture=%.3f, focus=%.1f)\n",
                           cam.aperture > 0.f ? "ON" : "OFF", cam.aperture, cam.focus_dist);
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
                    cam.yaw   += ev.motion.xrel * look_speed;
                    cam.pitch -= ev.motion.yrel * look_speed;
                    if (cam.pitch >  1.5f) cam.pitch =  1.5f;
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
            move = move * (move_speed * dt / sqrtf(len2));
            cam.pos = cam.pos + move;
        }

        // Reset accumulation if camera moved
        bool cam_moved = (cam.pos.x != prev_cam.pos.x || cam.pos.y != prev_cam.pos.y ||
                          cam.pos.z != prev_cam.pos.z || cam.yaw != prev_cam.yaw ||
                          cam.pitch != prev_cam.pitch || cam.aperture != prev_cam.aperture ||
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
        pathtrace_kernel<<<grid, block>>>(d_accum, d_framebuffer, WIDTH, HEIGHT, frame,
            cam, d_tris, num_tris, d_nodes, num_nodes, d_mats,
            d_albedo, d_normal,
            d_lights, num_lights
#ifdef USE_HW_RT
            , hw_root_ptr, hw_desc
#endif
            , d_box_hits, d_tri_hits
            , denoiser_active ? 4 : 8
            );
        HIP_CHECK(hipDeviceSynchronize());
        if (show_debug) {
            HIP_CHECK(hipMemcpy(&h_box_hits, d_box_hits, sizeof(uint32_t), hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(&h_tri_hits, d_tri_hits, sizeof(uint32_t), hipMemcpyDeviceToHost));
        }
        float ms = dt * 1000.0f;
        avg_ms  = avg_ms  * (1.f - EMA_ALPHA) + ms * EMA_ALPHA;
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
            const char *oidn_err = nullptr;
            if (oidn_device.getError(oidn_err) != oidn::Error::None)
                fprintf(stderr, "OIDN: %s\n", oidn_err);
            tonemap_kernel<<<(n + 255) / 256, 256>>>((const float3*)oidn_output.getData(), d_framebuffer, n);
        }

        // Copy to host and display
        HIP_CHECK(hipMemcpy(h_framebuffer, d_framebuffer,
            WIDTH * HEIGHT * sizeof(uint32_t), hipMemcpyDeviceToHost));

        // Save PPM on 'P' keypress (or first frame if -dump flag ever added)
        if (keys[SDL_SCANCODE_P]) {
            FILE *f = fopen("frame.ppm", "wb");
            if (f) {
                fprintf(f, "P6\n%d %d\n255\n", WIDTH, HEIGHT);
                for (int i = 0; i < WIDTH * HEIGHT; i++) {
                    uint32_t px = h_framebuffer[i];
                    uint8_t rgb[3] = { (uint8_t)(px & 0xFF),
                                       (uint8_t)((px >> 8) & 0xFF),
                                       (uint8_t)((px >> 16) & 0xFF) };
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
    HIP_CHECK(hipFree(d_tris));
    HIP_CHECK(hipFree(d_mats));
    HIP_CHECK(hipFree(d_nodes));
    HIP_CHECK(hipFree(d_lights));
#ifdef USE_HW_RT
    HIP_CHECK(hipFree(d_hw_bvh));
#endif
    SDL_DestroyTexture(texture);
    SDL_DestroyRenderer(renderer);
    SDL_DestroyWindow(window);
    SDL_Quit();
    return 0;
}
