#pragma once
#include "../math.h"
#include "../scene.h"
#include "traverse_sw.hip"
#ifdef USE_HW_RT
#include "traverse_hw.hip"
#endif
#include <cfloat>

// Forward declaration — defined in pathtrace.hip
__device__ inline bool
trace_scene(const Ray& ray, const Instance* instances, int num_instances,
            const Material* mats, HitInfo& hit, int& local_box, int& local_tri);

// Helper: generate primary ray for pixel (x, y), no jitter
__device__ inline Ray
debug_primary_ray(int x, int y, int width, int height, Camera cam) {
    float aspect = (float)width / height;
    float half_h = tanf(cam.fov * 0.5f);
    float3 fwd, right, up;
    cam.get_axes(fwd, right, up);
    float u = (2.0f * (x + 0.5f) / width - 1.0f);
    float v = (1.0f - 2.0f * (y + 0.5f) / height);
    float3 dir = normalize(fwd + right * (u * aspect * half_h) + up * (v * half_h));
    return make_ray(cam.pos, dir);
}

// Helper: write RGB float3 [0,1] to ABGR8888 framebuffer
__device__ inline void
write_pixel(uint32_t* framebuffer, int idx, float3 c) {
    framebuffer[idx] = (0xFFu << 24)
        | ((uint8_t)(c.z * 255.f) << 16)
        | ((uint8_t)(c.y * 255.f) << 8)
        | (uint8_t)(c.x * 255.f);
}

// Helper: heatmap color (0 = black → blue → green → yellow → red = 1)
__device__ inline float3
heatmap(float t) {
    t = fminf(fmaxf(t, 0.f), 1.f);
    if (t < 0.25f) {
        float s = t / 0.25f;
        return make_float3(0, 0, s);
    } else if (t < 0.5f) {
        float s = (t - 0.25f) / 0.25f;
        return make_float3(0, s, 1.f - s);
    } else if (t < 0.75f) {
        float s = (t - 0.5f) / 0.25f;
        return make_float3(s, 1.f, 0);
    } else {
        float s = (t - 0.75f) / 0.25f;
        return make_float3(1.f, 1.f - s, 0);
    }
}

// Debug mode 1: BVH traversal heatmap (box nodes visited per ray)
__global__ void
debug_bvh_kernel(uint32_t* framebuffer, int width, int height, Camera cam,
                 const Instance* instances, int num_instances) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    Ray ray = debug_primary_ray(x, y, width, height, cam);

    int total_box = 0, total_tri = 0;
    HitInfo hit;
    trace_scene(ray, instances, num_instances, nullptr, hit, total_box, total_tri);

    write_pixel(framebuffer, y * width + x, heatmap((float)total_box / 60.f));
}

// Debug mode 2: instance overdraw (how many instances the ray intersects)
__global__ void
debug_overdraw_kernel(uint32_t* framebuffer, int width, int height, Camera cam,
                      const Instance* instances, int num_instances) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    Ray ray = debug_primary_ray(x, y, width, height, cam);

    // Count instances that return a hit (not just tested — actually intersected)
    int hit_count = 0;
    for (int inst = 0; inst < num_instances; inst++) {
        const Instance& i = instances[inst];
        float3 local_origin  = mul_point(i.world_to_model, ray.origin);
        float3 local_dir_raw = mul_dir(i.world_to_model, ray.dir);
        float dir_scale = length(local_dir_raw);
        if (dir_scale < 1e-8f) continue;
        Ray local_ray = make_ray(local_origin, local_dir_raw * (1.f / dir_scale));

        int dummy_box = 0, dummy_tri = 0;
        HitInfo local_hit;
#ifdef USE_HW_RT
        if (hw_bvh_traverse(local_ray, i.bvh_desc, i.bvh_root, i.d_tris,
                            local_hit, dummy_box, dummy_tri))
            hit_count++;
#endif
    }

    // 1 hit = ideal (blue), num_instances hits = worst (red)
    write_pixel(framebuffer, y * width + x,
                heatmap((float)(hit_count - 1) / fmaxf((float)(num_instances - 1), 1.f)));
}

// Debug mode 3: world-space normals mapped to RGB
__global__ void
debug_normal_kernel(uint32_t* framebuffer, int width, int height, Camera cam,
                    const Instance* instances, int num_instances) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    Ray ray = debug_primary_ray(x, y, width, height, cam);

    int dummy_box = 0, dummy_tri = 0;
    HitInfo hit;
    float3 c = make_float3(0, 0, 0);
    if (trace_scene(ray, instances, num_instances, nullptr, hit, dummy_box, dummy_tri)) {
        float3 n = hit.normal;
        if (dot(n, ray.dir) > 0) n = -n;
        c = n * 0.5f + make_float3(0.5f, 0.5f, 0.5f);
    }

    write_pixel(framebuffer, y * width + x, c);
}

// Debug mode 4: depth (near = white, far = black)
__global__ void
debug_depth_kernel(uint32_t* framebuffer, int width, int height, Camera cam,
                   const Instance* instances, int num_instances) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    Ray ray = debug_primary_ray(x, y, width, height, cam);

    int dummy_box = 0, dummy_tri = 0;
    HitInfo hit;
    float3 c = make_float3(0, 0, 0);
    if (trace_scene(ray, instances, num_instances, nullptr, hit, dummy_box, dummy_tri)) {
        float d = fminf(1.f / (hit.t * 0.2f), 1.f);
        c = make_float3(d, d, d);
    }

    write_pixel(framebuffer, y * width + x, c);
}

// Debug mode 5: wireframe (triangle edges highlighted)
__global__ void
debug_wireframe_kernel(uint32_t* framebuffer, int width, int height, Camera cam,
                       const Instance* instances, int num_instances) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    Ray ray = debug_primary_ray(x, y, width, height, cam);

    int dummy_box = 0, dummy_tri = 0;
    HitInfo hit;
    float3 c = make_float3(0, 0, 0);
    if (trace_scene(ray, instances, num_instances, nullptr, hit, dummy_box, dummy_tri)) {
        float u = hit.bary_u, v = hit.bary_v, w = 1.f - u - v;
        // Edge detection: thin line where any barycentric is near 0
        float edge = fminf(u, fminf(v, w));
        float thickness = 0.02f;
        if (edge < thickness) {
            c = make_float3(1, 1, 1);  // white edge
        } else {
            // Dim shading based on normal facing camera
            float3 n = hit.normal;
            if (dot(n, ray.dir) > 0) n = -n;
            float facing = fmaxf(dot(n, ray.dir * -1.f), 0.1f);
            c = make_float3(facing * 0.15f, facing * 0.15f, facing * 0.2f);
        }
    }

    write_pixel(framebuffer, y * width + x, c);
}

// Debug mode 6: procedural checker based on world-space position
__global__ void
debug_checker_kernel(uint32_t* framebuffer, int width, int height, Camera cam,
                     const Instance* instances, int num_instances) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    Ray ray = debug_primary_ray(x, y, width, height, cam);

    int dummy_box = 0, dummy_tri = 0;
    HitInfo hit;
    float3 c = make_float3(0, 0, 0);
    if (trace_scene(ray, instances, num_instances, nullptr, hit, dummy_box, dummy_tri)) {
        float3 p = ray.origin + ray.dir * hit.t;
        // Checker: alternate every 0.5 units along each axis
        float scale = 2.f;
        int cx = (int)floorf(p.x * scale);
        int cy = (int)floorf(p.y * scale);
        int cz = (int)floorf(p.z * scale);
        bool white = ((cx + cy + cz) & 1) == 0;
        // Shade by facing angle for depth
        float3 n = hit.normal;
        if (dot(n, ray.dir) > 0) n = -n;
        float facing = fmaxf(dot(n, ray.dir * -1.f), 0.15f);
        c = white ? make_float3(facing * 0.9f, facing * 0.9f, facing * 0.85f)
                  : make_float3(facing * 0.2f, facing * 0.2f, facing * 0.25f);
    }

    write_pixel(framebuffer, y * width + x, c);
}
