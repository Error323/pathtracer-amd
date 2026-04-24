#pragma once
#include "../math.h"
#include "../scene.h"
#include "../bvh.h"
#include "traverse_sw.hip"
#ifdef USE_HW_RT
#include "traverse_hw.hip"
#endif

// RNG: PCG hash

__device__ inline uint32_t pcg_hash(uint32_t input) {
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

__device__ inline float3 sample_hemisphere_cosine(float3 n, RNG &rng) {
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

// Path tracing kernel

__global__ void pathtrace_kernel(float4 *accum, uint32_t *framebuffer,
                                 int width, int height, int frame,
                                 Camera cam,
                                 const Triangle *tris, int num_tris,
                                 const BVHNode *nodes, int num_nodes,
                                 const Material *mats,
                                 float3 *albedo_buf, float3 *normal_buf,
                                 const AreaLight *lights, int num_lights
#ifdef USE_HW_RT
                                 , uint32_t hw_root_ptr, uint4 hw_desc
#endif
                                 , uint32_t *box_hit_count, uint32_t *tri_hit_count
                                 ) {
#ifdef USE_HW_RT
    (void)num_tris; (void)nodes; (void)num_nodes;  // only used in SW path
#endif
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    RNG rng;
    rng.init(x, y, width, frame);

    float u = (2.0f * (x + rng.next()) / width  - 1.0f);
    float v = (1.0f - 2.0f * (y + rng.next()) / height);

    float aspect = (float)width / height;
    float half_h = tanf(cam.fov * 0.5f);

    float3 fwd, right, up;
    cam.get_axes(fwd, right, up);
    float3 dir = normalize(fwd + right * (u * aspect * half_h) + up * (v * half_h));

    Ray ray;
    if (cam.aperture > 0.f) {
        // Thin-lens DOF: jitter origin on disk, converge at focal plane
        float r = sqrtf(rng.next()) * cam.aperture;
        float theta = 2.0f * M_PI * rng.next();
        float3 lens_offset = right * (r * cosf(theta)) + up * (r * sinf(theta));
        float3 focus_point = cam.pos + dir * (cam.focus_dist / dot(dir, fwd));
        ray = make_ray(cam.pos + lens_offset, normalize(focus_point - cam.pos - lens_offset));
    } else {
        ray = make_ray(cam.pos, dir);
    }

    float3 throughput = make_float3(1, 1, 1);
    float3 color = make_float3(0, 0, 0);
    float3 first_albedo = make_float3(0.f, 0.f, 0.f);
    float3 first_normal = make_float3(0.f, 0.f, 0.f);
    int local_box = 0, local_tri = 0;
    bool specular_bounce = true;  // camera ray counts as specular for emission

    constexpr int MAX_BOUNCES = 8;

    for (int bounce = 0; bounce < MAX_BOUNCES; bounce++) {
        HitInfo hit;
#ifdef USE_HW_RT
        if (!hw_bvh_traverse(ray, hw_desc, hw_root_ptr, tris, hit, local_box, local_tri))
            break;
#else
        if (!bvh_traverse(ray, nodes, num_nodes, tris, hit, local_box, local_tri))
            break;
#endif

        const Material &mat = mats[hit.mat_id];

        float3 n = hit.normal;
        bool back_face = dot(n, ray.dir) > 0;

        // Opaque back-faces are transparent (see through walls from outside)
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

        // Only count emission on specular paths / camera ray (NEE handles diffuse)
        if (specular_bounce)
            color += vmul(throughput, mat.emission);

        if (mat.type == MAT_LIGHT) {
            break;
        } else if (mat.type == MAT_DIFFUSE) {
            // --- NEE: sample a random light ---
            if (num_lights > 0) {
                int li = (int)(rng.next() * num_lights);
                if (li >= num_lights) li = num_lights - 1;
                const AreaLight &light = lights[li];

                float3 lp = light.pos + light.edge1 * rng.next() + light.edge2 * rng.next();
                float3 to_light = lp - hit_pos;
                float dist2 = dot(to_light, to_light);
                float dist = sqrtf(dist2);
                float3 light_dir = to_light * (1.f / dist);

                float cos_hit   = dot(n, light_dir);
                float cos_light = dot(light.normal, light_dir * -1.f);

                if (cos_hit > 0.f && cos_light > 0.f) {
                    Ray shadow_ray = make_ray(hit_pos + n * 1e-4f, light_dir);
                    HitInfo shadow_hit;
                    bool shadow_blocked;
#ifdef USE_HW_RT
                    shadow_blocked = hw_bvh_traverse(shadow_ray, hw_desc, hw_root_ptr, tris,
                                                     shadow_hit, local_box, local_tri);
#else
                    shadow_blocked = bvh_traverse(shadow_ray, nodes, num_nodes, tris,
                                                  shadow_hit, local_box, local_tri);
#endif
                    if (!shadow_blocked || shadow_hit.t >= dist - 0.01f) {
                        float geom = cos_hit * cos_light * light.area / ((float)M_PI * dist2);
                        float3 direct = vmul(mat.albedo, light.emission) * geom;
                        // Scale by num_lights to compensate for random light selection (pdf = 1/num_lights)
                        color += vmul(throughput, direct) * (float)num_lights;
                    }
                }
            }

            // Indirect bounce
            float3 new_dir = sample_hemisphere_cosine(n, rng);
            throughput = vmul(throughput, mat.albedo);
            ray = make_ray(hit_pos + n * 1e-4f, new_dir);
            specular_bounce = false;
        } else if (mat.type == MAT_MIRROR) {
            float3 new_dir = reflect(ray.dir, n);
            throughput = vmul(throughput, mat.albedo);
            ray = make_ray(hit_pos + n * 1e-4f, new_dir);
            specular_bounce = true;
        } else if (mat.type == MAT_GLASS) {
            // n is already flipped to face the incoming ray (line above).
            // Use it directly for refract/reflect — no second flip needed.
            float ior = 1.5f;
            constexpr float GLASS_ROUGHNESS = 0.03f;  // 0 = perfect, higher = frostier
            bool entering = dot(ray.dir, hit.normal) < 0;
            float eta = entering ? (1.0f / ior) : ior;

            float3 refracted;
            float cos_theta = fminf(fabsf(dot(ray.dir, n)), 1.0f);
            float fresnel = schlick(cos_theta, ior);

            if (!refract(ray.dir, n, eta, refracted) || rng.next() < fresnel) {
                float3 new_dir = reflect(ray.dir, n);
                // Frost: perturb reflection direction
                new_dir = normalize(new_dir + sample_hemisphere_cosine(new_dir, rng) * GLASS_ROUGHNESS);
                ray = make_ray(hit_pos + n * 1e-4f, new_dir);
            } else {
                // Frost: perturb refraction direction
                float3 ref_dir = normalize(refracted);
                ref_dir = normalize(ref_dir + sample_hemisphere_cosine(ref_dir, rng) * GLASS_ROUGHNESS);
                ray = make_ray(hit_pos - n * 1e-4f, ref_dir);
            }
            throughput = vmul(throughput, mat.albedo);
            specular_bounce = true;
        }

        if (bounce >= 3) {
            float p = fmaxf(throughput.x, fmaxf(throughput.y, throughput.z));
            if (rng.next() > p) break;
            throughput = throughput * (1.0f / p);
        }
    }

    // Accumulate per-ray stats (one atomicAdd per pixel, not per test)
    atomicAdd(box_hit_count, (uint32_t)local_box);
    atomicAdd(tri_hit_count, (uint32_t)local_tri);

    // Accumulate
    int idx = y * width + x;

    // Write denoiser aux buffers
    albedo_buf[idx] = first_albedo;
    normal_buf[idx] = first_normal;
    float4 prev = accum[idx];
    float n_samples = prev.w + 1.0f;
    float4 acc;
    acc.x = prev.x + (color.x - prev.x) / n_samples;
    acc.y = prev.y + (color.y - prev.y) / n_samples;
    acc.z = prev.z + (color.z - prev.z) / n_samples;
    acc.w = n_samples;
    accum[idx] = acc;

    // ACES tone mapping (Narkowicz 2015) + sRGB gamma
    float3 c = make_float3(acc.x, acc.y, acc.z);
    c = make_float3(
        (c.x * (2.51f * c.x + 0.03f)) / (c.x * (2.43f * c.x + 0.59f) + 0.14f),
        (c.y * (2.51f * c.y + 0.03f)) / (c.y * (2.43f * c.y + 0.59f) + 0.14f),
        (c.z * (2.51f * c.z + 0.03f)) / (c.z * (2.43f * c.z + 0.59f) + 0.14f)
    );
    c.x = fminf(fmaxf(c.x, 0.0f), 1.0f);
    c.y = fminf(fmaxf(c.y, 0.0f), 1.0f);
    c.z = fminf(fmaxf(c.z, 0.0f), 1.0f);
    c.x = powf(c.x, 1.0f / 2.2f);
    c.y = powf(c.y, 1.0f / 2.2f);
    c.z = powf(c.z, 1.0f / 2.2f);

    uint8_t rb = (uint8_t)(c.x * 255.0f);
    uint8_t gb = (uint8_t)(c.y * 255.0f);
    uint8_t bb = (uint8_t)(c.z * 255.0f);
    framebuffer[idx] = (0xFFu << 24) | (bb << 16) | (gb << 8) | rb;
}

// Pack float4 accumulation buffer → float3 for OIDN (GPU-side, no CPU round-trip)
__global__ void pack_color_kernel(const float4 *accum, float3 *color, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        color[i] = make_float3(accum[i].x, accum[i].y, accum[i].z);
}

// Tone-map denoised float3 HDR → ABGR8888 framebuffer (GPU-side)
__global__ void tonemap_kernel(const float3 *input, uint32_t *framebuffer, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float3 c = input[i];
    // ACES
    c = make_float3(
        (c.x * (2.51f * c.x + 0.03f)) / (c.x * (2.43f * c.x + 0.59f) + 0.14f),
        (c.y * (2.51f * c.y + 0.03f)) / (c.y * (2.43f * c.y + 0.59f) + 0.14f),
        (c.z * (2.51f * c.z + 0.03f)) / (c.z * (2.43f * c.z + 0.59f) + 0.14f)
    );
    c.x = fminf(fmaxf(c.x, 0.f), 1.f);
    c.y = fminf(fmaxf(c.y, 0.f), 1.f);
    c.z = fminf(fmaxf(c.z, 0.f), 1.f);
    c.x = powf(c.x, 1.f / 2.2f);
    c.y = powf(c.y, 1.f / 2.2f);
    c.z = powf(c.z, 1.f / 2.2f);
    uint8_t rb = (uint8_t)(c.x * 255.f);
    uint8_t gb = (uint8_t)(c.y * 255.f);
    uint8_t bb = (uint8_t)(c.z * 255.f);
    framebuffer[i] = (0xFFu << 24) | (bb << 16) | (gb << 8) | rb;
}
