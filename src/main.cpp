#include <hip/hip_runtime.h>
#include <SDL3/SDL.h>
#include <cstdio>
#include <cstdint>
#include <cmath>

#include "math.h"
#include "scene.h"
#include "bvh.h"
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

int main(int argc, char **argv) {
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

    // --- Build scene ---
    Triangle *box_tris = nullptr;
    Material *h_mats = nullptr;
    int num_box_tris = 0, num_mats = 0;
    build_cornell_box(box_tris, num_box_tris, h_mats, num_mats);

    // Load Stanford Dragon (optional — skip gracefully if file not found)
    Triangle *dragon_tris = nullptr;
    int num_dragon_tris = 0;
    bool has_dragon = load_obj("models/dragon.obj", dragon_tris, num_dragon_tris, 0);
    if (has_dragon) {
        // y offset = -y_min * scale = 0.283 * 3 = 0.849 to sit on floor
        transform_obj(dragon_tris, num_dragon_tris, 3.0f, make_float3(2.78f, 0.849f, -2.78f));
    }

    int num_tris = num_box_tris + num_dragon_tris;
    Triangle *h_tris = new Triangle[num_tris];
    memcpy(h_tris, box_tris, num_box_tris * sizeof(Triangle));
    if (has_dragon)
        memcpy(h_tris + num_box_tris, dragon_tris, num_dragon_tris * sizeof(Triangle));
    delete[] box_tris;
    delete[] dragon_tris;

    printf("Scene: %d triangles, %d materials\n", num_tris, num_mats);

    // --- Build BVH ---
    BVHNode *h_nodes = nullptr;
    int num_nodes = 0;
    build_bvh(h_tris, num_tris, h_nodes, num_nodes);
    printf("BVH: %d nodes\n", num_nodes);

    // --- Upload to GPU ---
    Triangle *d_tris = nullptr;
    Material *d_mats = nullptr;
    BVHNode  *d_nodes = nullptr;
    HIP_CHECK(hipMalloc(&d_tris, num_tris * sizeof(Triangle)));
    HIP_CHECK(hipMalloc(&d_mats, num_mats * sizeof(Material)));
    HIP_CHECK(hipMalloc(&d_nodes, num_nodes * sizeof(BVHNode)));
    HIP_CHECK(hipMemcpy(d_tris, h_tris, num_tris * sizeof(Triangle), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_mats, h_mats, num_mats * sizeof(Material), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_nodes, h_nodes, num_nodes * sizeof(BVHNode), hipMemcpyHostToDevice));

    // --- Framebuffer + accumulation buffer ---
    uint32_t *d_framebuffer = nullptr;
    float4   *d_accum = nullptr;
    uint32_t *h_framebuffer = (uint32_t *)malloc(WIDTH * HEIGHT * sizeof(uint32_t));
    HIP_CHECK(hipMalloc(&d_framebuffer, WIDTH * HEIGHT * sizeof(uint32_t)));
    HIP_CHECK(hipMalloc(&d_accum, WIDTH * HEIGHT * sizeof(float4)));
    HIP_CHECK(hipMemset(d_accum, 0, WIDTH * HEIGHT * sizeof(float4)));

    // --- Camera ---
    Camera cam = {};
    cam.pos = make_float3(2.78f, 2.78f, 2.0f);
    cam.yaw = 0;
    cam.pitch = 0;
    cam.fov = 60.0f * M_PI / 180.0f;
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
                          cam.pitch != prev_cam.pitch);
        if (cam_moved) {
            HIP_CHECK(hipMemset(d_accum, 0, WIDTH * HEIGHT * sizeof(float4)));
            frame = 0;
            prev_cam = cam;
        }

        // Render
        dim3 block(16, 16);
        dim3 grid((WIDTH + block.x - 1) / block.x, (HEIGHT + block.y - 1) / block.y);
        pathtrace_kernel<<<grid, block>>>(d_accum, d_framebuffer, WIDTH, HEIGHT, frame,
            cam, d_tris, num_tris, d_nodes, num_nodes, d_mats);
        HIP_CHECK(hipDeviceSynchronize());
        frame++;

        // Copy to host and display
        HIP_CHECK(hipMemcpy(h_framebuffer, d_framebuffer,
            WIDTH * HEIGHT * sizeof(uint32_t), hipMemcpyDeviceToHost));

        SDL_UpdateTexture(texture, NULL, h_framebuffer, WIDTH * sizeof(uint32_t));
        SDL_RenderTexture(renderer, texture, NULL, NULL);
        SDL_RenderPresent(renderer);

        if (frame % 10 == 0) {
            char title[128];
            snprintf(title, sizeof(title), "RDNA3 Path Tracer | %d spp | %.1f ms/frame",
                     frame, dt * 1000.0f);
            SDL_SetWindowTitle(window, title);
        }
    }

    // Cleanup
    free(h_framebuffer);
    delete[] h_tris;
    delete[] h_mats;
    delete[] h_nodes;
    HIP_CHECK(hipFree(d_framebuffer));
    HIP_CHECK(hipFree(d_accum));
    HIP_CHECK(hipFree(d_tris));
    HIP_CHECK(hipFree(d_mats));
    HIP_CHECK(hipFree(d_nodes));
    SDL_DestroyTexture(texture);
    SDL_DestroyRenderer(renderer);
    SDL_DestroyWindow(window);
    SDL_Quit();
    return 0;
}
