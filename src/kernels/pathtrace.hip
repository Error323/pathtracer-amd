#pragma once
#include "../bvh.h"
#include "../math.h"
#include "../scene.h"
#include "traverse_sw.hip"
#ifdef USE_HW_RT
#include "traverse_hw.hip"
#endif
#include <cfloat>

// RNG: PCG hash

__device__ inline uint32_t
pcg_hash(uint32_t input) {
    uint32_t state = input * 747796405u + 2891336453u;
    uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

struct RNG {
    uint32_t state;
    __device__ void init(int x, int y, int width, int frame) {
        state = pcg_hash((uint32_t)(y * width + x) ^ pcg_hash((uint32_t)frame));
    }
    __device__ float next() {
        state = pcg_hash(state);
        return (float)state / 4294967296.0f;
    }
};

// Cosine-weighted hemisphere sampling

__device__ inline float3
sample_hemisphere_cosine(float3 n, RNG& rng) {
    float u1 = rng.next();
    float u2 = rng.next();
    float r = sqrtf(u1);
    float theta = 2.0f * M_PI * u2;

    float x = r * cosf(theta);
    float y = r * sinf(theta);
    float z = sqrtf(1.0f - u1);

    float3 t;
    if (fabsf(n.x) > 0.9f)
        t = make_float3(0, 1, 0);
    else
        t = make_float3(1, 0, 0);
    float3 b1 = normalize(cross(n, t));
    float3 b2 = cross(n, b1);

    return b1 * x + b2 * y + n * z;
}

// Trace a ray against all instances, return closest hit in world space
__device__ inline bool
trace_scene(const Ray& ray, const Instance* instances, int num_instances, const Material* /*mats*/, HitInfo& hit,
            int& local_box, int& local_tri) {
    hit.t = FLT_MAX;
    bool found = false;

    for (int inst = 0; inst < num_instances; inst++) {
        const Instance& i = instances[inst];

        // Transform ray to model-local space
        float3 local_origin = mul_point(i.world_to_model, ray.origin);
        float3 local_dir_raw = mul_dir(i.world_to_model, ray.dir);
        float dir_scale = length(local_dir_raw);
        if (dir_scale < 1e-8f) continue;
        Ray local_ray = make_ray(local_origin, local_dir_raw * (1.f / dir_scale));

        HitInfo local_hit;
#ifdef USE_HW_RT
        if (hw_bvh_traverse(local_ray, i.bvh_desc, i.bvh_root, i.d_tris, local_hit, local_box, local_tri)) {
#else
        (void)local_ray;
        (void)local_hit;
        if (false) {
#endif
            float world_t = local_hit.t / dir_scale;
            if (world_t > 1e-4f && world_t < hit.t) {
                hit.t = world_t;
                hit.normal = normalize(mul_normal(i.world_to_model, local_hit.normal));
                hit.mat_id = local_hit.mat_id + i.mat_offset;
                found = true;
            }
        }
    }
    return found;
}

// Path tracing kernel — 1 spp/frame, unbiased Monte Carlo with instancing

__global__ void
pathtrace_kernel(float4* accum, uint32_t* framebuffer, int width, int height, int frame, Camera cam,
                 const Material* mats, const Instance* instances, int num_instances, float3* albedo_buf,
                 float3* normal_buf, uint32_t* box_hit_count, uint32_t* tri_hit_count, int max_bounces) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    RNG rng;
    rng.init(x, y, width, frame);

    // Ray generation (jittered for AA)
    float aspect = (float)width / height;
    float half_h = tanf(cam.fov * 0.5f);
    float3 fwd, right, up;
    cam.get_axes(fwd, right, up);

    float u = (2.0f * (x + rng.next()) / width - 1.0f);
    float v = (1.0f - 2.0f * (y + rng.next()) / height);
    float3 dir = normalize(fwd + right * (u * aspect * half_h) + up * (v * half_h));

    Ray ray;
    if (cam.aperture > 0.f) {
        float r = sqrtf(rng.next()) * cam.aperture;
        float theta = 2.0f * M_PI * rng.next();
        float3 lens_offset = right * (r * cosf(theta)) + up * (r * sinf(theta));
        float3 focus_point = cam.pos + dir * (cam.focus_dist / dot(dir, fwd));
        ray = make_ray(cam.pos + lens_offset, normalize(focus_point - cam.pos - lens_offset));
    } else {
        ray = make_ray(cam.pos, dir);
    }

    // Path trace
    float3 throughput = make_float3(1, 1, 1);
    float3 color = make_float3(0, 0, 0);
    float3 first_albedo = make_float3(0.f, 0.f, 0.f);
    float3 first_normal = make_float3(0.f, 0.f, 0.f);
    int local_box = 0, local_tri = 0;
    int idx = y * width + x;

    for (int bounce = 0; bounce < max_bounces; bounce++) {
        HitInfo hit;
        if (!trace_scene(ray, instances, num_instances, mats, hit, local_box, local_tri)) {
            // Sky
            float sky_t = fmaxf(ray.dir.y, 0.f);
            float3 sky = make_float3(0.25f, 0.27f, 0.3f) * (1.f - sky_t) + make_float3(0.1f, 0.2f, 0.4f) * sky_t;
            if (ray.dir.y < 0.f) sky = make_float3(0.08f, 0.11f, 0.17f);
            color += vmul(throughput, sky);
            break;
        }

        const Material& mat = mats[hit.mat_id];
        float3 n = hit.normal;
        bool back_face = dot(n, ray.dir) > 0;

        if (back_face && mat.type == MAT_DIFFUSE) {
            ray = make_ray(ray.origin + ray.dir * (hit.t + 1e-4f), ray.dir);
            continue;
        }
        if (back_face) n = -n;

        float3 hit_pos = ray.origin + ray.dir * hit.t;

        if (bounce == 0) {
            first_albedo = mat.albedo;
            first_normal = n;
        }

        color += vmul(throughput, mat.emission);

        if (mat.type == MAT_LIGHT) {
            break;
        } else if (mat.type == MAT_DIFFUSE) {
            throughput = vmul(throughput, mat.albedo);
            ray = make_ray(hit_pos + n * 1e-4f, sample_hemisphere_cosine(n, rng));
        } else if (mat.type == MAT_MIRROR) {
            throughput = vmul(throughput, mat.albedo);
            ray = make_ray(hit_pos + n * 1e-4f, reflect(ray.dir, n));
        } else if (mat.type == MAT_GLASS) {
            float ior = 1.5f;
            constexpr float ROUGHNESS = 0.01f;
            bool entering = dot(ray.dir, hit.normal) < 0;
            float eta = entering ? (1.0f / ior) : ior;
            float3 refracted;
            float cos_theta = fminf(fabsf(dot(ray.dir, n)), 1.0f);
            float fresnel = schlick(cos_theta, ior);

            if (!refract(ray.dir, n, eta, refracted) || rng.next() < fresnel) {
                float3 d = reflect(ray.dir, n);
                d = normalize(d + sample_hemisphere_cosine(d, rng) * ROUGHNESS);
                ray = make_ray(hit_pos + n * 1e-4f, d);
            } else {
                float3 d = normalize(refracted);
                d = normalize(d + sample_hemisphere_cosine(d, rng) * ROUGHNESS);
                ray = make_ray(hit_pos - n * 1e-4f, d);
            }
            throughput = vmul(throughput, mat.albedo);
        } else if (mat.type == MAT_PLASTIC) {
            // Dielectric Fresnel coat (white specular) over colored diffuse
            float cos_theta = fminf(fabsf(dot(ray.dir, n)), 1.0f);
            float fresnel = schlick(cos_theta, 1.5f);
            if (rng.next() < fresnel) {
                // Specular reflection (white, slightly rough)
                float3 d = reflect(ray.dir, n);
                d = normalize(d + sample_hemisphere_cosine(d, rng) * 0.05f);
                ray = make_ray(hit_pos + n * 1e-4f, d);
                // No color — specular reflection is white for dielectrics
            } else {
                // Diffuse (colored)
                throughput = vmul(throughput, mat.albedo);
                ray = make_ray(hit_pos + n * 1e-4f, sample_hemisphere_cosine(n, rng));
            }
        } else if (mat.type == MAT_METAL) {
            // Metallic reflection: colored by albedo (unlike dielectric white reflection)
            // Schlick Fresnel with high base reflectivity from albedo color
            constexpr float ROUGHNESS = 0.02f;
            float cos_theta = fminf(fabsf(dot(ray.dir, n)), 1.0f);
            float3 f0 = mat.albedo;  // metals: F0 = albedo color
            // Schlick per-channel: F = F0 + (1-F0)*(1-cos)^5
            float one_minus_cos5 = powf(1.0f - cos_theta, 5.0f);
            float3 fresnel = f0 + (make_float3(1,1,1) - f0) * one_minus_cos5;
            throughput = vmul(throughput, fresnel);
            float3 d = reflect(ray.dir, n);
            d = normalize(d + sample_hemisphere_cosine(d, rng) * ROUGHNESS);
            ray = make_ray(hit_pos + n * 1e-4f, d);
        }

        if (bounce >= 3) {
            float p = fmaxf(throughput.x, fmaxf(throughput.y, throughput.z));
            if (rng.next() > p) break;
            throughput = throughput * (1.0f / p);
        }
    }

    // Firefly clamp
    constexpr float MAX_SAMPLE = 10.f;
    color.x = fminf(color.x, MAX_SAMPLE);
    color.y = fminf(color.y, MAX_SAMPLE);
    color.z = fminf(color.z, MAX_SAMPLE);

    // Stats
    atomicAdd(box_hit_count, (uint32_t)local_box);
    atomicAdd(tri_hit_count, (uint32_t)local_tri);

    // Denoiser aux buffers
    albedo_buf[idx] = first_albedo;
    normal_buf[idx] = first_normal;

    // Accumulate (running average)
    float4 prev = accum[idx];
    float n_samples = prev.w + 1.0f;
    float4 acc;
    acc.x = prev.x + (color.x - prev.x) / n_samples;
    acc.y = prev.y + (color.y - prev.y) / n_samples;
    acc.z = prev.z + (color.z - prev.z) / n_samples;
    acc.w = n_samples;
    accum[idx] = acc;

    // ACES tone mapping + sRGB gamma
    float3 c = make_float3(acc.x, acc.y, acc.z);
    c = make_float3((c.x * (2.51f * c.x + 0.03f)) / (c.x * (2.43f * c.x + 0.59f) + 0.14f),
                    (c.y * (2.51f * c.y + 0.03f)) / (c.y * (2.43f * c.y + 0.59f) + 0.14f),
                    (c.z * (2.51f * c.z + 0.03f)) / (c.z * (2.43f * c.z + 0.59f) + 0.14f));
    c.x = powf(fminf(fmaxf(c.x, 0.f), 1.f), 1.f / 2.2f);
    c.y = powf(fminf(fmaxf(c.y, 0.f), 1.f), 1.f / 2.2f);
    c.z = powf(fminf(fmaxf(c.z, 0.f), 1.f), 1.f / 2.2f);

    framebuffer[idx] =
        (0xFFu << 24) | ((uint8_t)(c.z * 255.f) << 16) | ((uint8_t)(c.y * 255.f) << 8) | (uint8_t)(c.x * 255.f);
}

// Pack float4 accumulation buffer → float3 for OIDN
__global__ void
pack_color_kernel(const float4* accum, float3* color, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) color[i] = make_float3(accum[i].x, accum[i].y, accum[i].z);
}

// Tone-map denoised float3 HDR → ABGR8888 framebuffer
__global__ void
tonemap_kernel(const float3* input, uint32_t* framebuffer, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float3 c = input[i];
    c = make_float3((c.x * (2.51f * c.x + 0.03f)) / (c.x * (2.43f * c.x + 0.59f) + 0.14f),
                    (c.y * (2.51f * c.y + 0.03f)) / (c.y * (2.43f * c.y + 0.59f) + 0.14f),
                    (c.z * (2.51f * c.z + 0.03f)) / (c.z * (2.43f * c.z + 0.59f) + 0.14f));
    c.x = powf(fminf(fmaxf(c.x, 0.f), 1.f), 1.f / 2.2f);
    c.y = powf(fminf(fmaxf(c.y, 0.f), 1.f), 1.f / 2.2f);
    c.z = powf(fminf(fmaxf(c.z, 0.f), 1.f), 1.f / 2.2f);
    framebuffer[i] =
        (0xFFu << 24) | ((uint8_t)(c.z * 255.f) << 16) | ((uint8_t)(c.y * 255.f) << 8) | (uint8_t)(c.x * 255.f);
}

// BVH debug visualization: heatmap of box nodes visited per ray
__global__ void
bvh_debug_kernel(uint32_t* framebuffer, int width, int height, Camera cam,
                 const Instance* instances, int num_instances) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    float aspect = (float)width / height;
    float half_h = tanf(cam.fov * 0.5f);
    float3 fwd, right, up;
    cam.get_axes(fwd, right, up);

    float u = (2.0f * (x + 0.5f) / width - 1.0f);
    float v = (1.0f - 2.0f * (y + 0.5f) / height);
    float3 dir = normalize(fwd + right * (u * aspect * half_h) + up * (v * half_h));
    Ray ray = make_ray(cam.pos, dir);

    int total_box = 0, total_tri = 0;
    HitInfo hit;
    trace_scene(ray, instances, num_instances, nullptr, hit, total_box, total_tri);

    // Heatmap: black (0 hits) → blue → green → yellow → red → white (many hits)
    float t = fminf((float)total_box / 60.f, 1.f);  // normalize to [0,1], 60 = hot
    float3 c;
    if (t < 0.25f) {
        float s = t / 0.25f;
        c = make_float3(0, 0, s);            // black → blue
    } else if (t < 0.5f) {
        float s = (t - 0.25f) / 0.25f;
        c = make_float3(0, s, 1.f - s);      // blue → green
    } else if (t < 0.75f) {
        float s = (t - 0.5f) / 0.25f;
        c = make_float3(s, 1.f, 0);          // green → yellow
    } else {
        float s = (t - 0.75f) / 0.25f;
        c = make_float3(1.f, 1.f - s, 0);    // yellow → red
    }

    int idx = y * width + x;
    framebuffer[idx] = (0xFFu << 24)
        | ((uint8_t)(c.z * 255.f) << 16)
        | ((uint8_t)(c.y * 255.f) << 8)
        | (uint8_t)(c.x * 255.f);
}
