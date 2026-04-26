#ifdef USE_HW_RT
#endif

// ─── ACES tone mapping (Narkowicz 2015) ─────────────────────────────────────

__host__ __device__ inline float3
aces_tonemap(float3 c) {
    return make_float3((c.x * (2.51f * c.x + 0.03f)) / (c.x * (2.43f * c.x + 0.59f) + 0.14f),
                       (c.y * (2.51f * c.y + 0.03f)) / (c.y * (2.43f * c.y + 0.59f) + 0.14f),
                       (c.z * (2.51f * c.z + 0.03f)) / (c.z * (2.43f * c.z + 0.59f) + 0.14f));
}

__host__ __device__ inline float3
gamma_correct(float3 c) {
    return make_float3(powf(fminf(fmaxf(c.x, 0.f), 1.f), 1.f / 2.2f), powf(fminf(fmaxf(c.y, 0.f), 1.f), 1.f / 2.2f),
                       powf(fminf(fmaxf(c.z, 0.f), 1.f), 1.f / 2.2f));
}

__host__ __device__ inline uint32_t
float3_to_abgr8(float3 c) {
    c = gamma_correct(aces_tonemap(c));
    return (0xFFu << 24) | ((uint8_t)(c.z * 255.f) << 16) | ((uint8_t)(c.y * 255.f) << 8) | (uint8_t)(c.x * 255.f);
}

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
        if (dir_scale < RAY_DEGEN_EPS) continue;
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
            if (world_t > RAY_EPSILON && world_t < hit.t) {
                hit.t = world_t;
                hit.normal = normalize(mul_normal(i.world_to_model, local_hit.normal));
                hit.mat_id = local_hit.mat_id + i.mat_offset;
                hit.bary_u = local_hit.bary_u;
                hit.bary_v = local_hit.bary_v;
                found = true;
            }
        }
    }
    return found;
}

// MIS power heuristic (beta=2): w = pa^2 / (pa^2 + pb^2)
__device__ inline float
power_heuristic(float pdf_a, float pdf_b) {
    float a2 = pdf_a * pdf_a;
    return a2 / (a2 + pdf_b * pdf_b);
}

// MIS light sample: explicitly sample a light and return the weighted contribution.
// The BSDF MIS term is handled in the main loop when the next bounce hits a light.
__device__ inline float3
mis_sample_light(float3 hit_pos, float3 n, float3 albedo, const AreaLight* lights, int num_lights,
                 const Instance* instances, int num_instances, const Material* mats, int& local_box, int& local_tri,
                 RNG& rng) {
    if (num_lights <= 0) return make_float3(0, 0, 0);

    int li = (int)(rng.next() * num_lights);
    if (li >= num_lights) li = num_lights - 1;
    const AreaLight& light = lights[li];

    float3 lp = light.pos + light.edge1 * rng.next() + light.edge2 * rng.next();
    float3 to_light = lp - hit_pos;
    float dist2 = dot(to_light, to_light);
    float dist = sqrtf(dist2);
    float3 light_dir = to_light * (1.f / dist);

    float cos_hit = dot(n, light_dir);
    float cos_light = dot(light.normal, light_dir * -1.f);

    if (cos_hit <= 0.f || cos_light <= 0.f) return make_float3(0, 0, 0);

    Ray shadow = make_ray(hit_pos + n * RAY_EPSILON, light_dir);
    HitInfo shadow_hit;
    bool blocked = trace_scene(shadow, instances, num_instances, mats, shadow_hit, local_box, local_tri);
    if (blocked && shadow_hit.t < dist - SHADOW_BIAS) return make_float3(0, 0, 0);

    float pdf_light = cos_light / (dist2 * light.area) / (float)num_lights;
    float pdf_bsdf = cos_hit / (float)M_PI;
    float w = power_heuristic(pdf_light, pdf_bsdf);
    float3 brdf = albedo * (1.f / (float)M_PI);
    return vmul(brdf, light.emission) * (cos_hit * w / pdf_light);
}

// Compute MIS BSDF weight when a diffuse BSDF sample hits a light.
// Called from the main loop when the next trace finds a MAT_LIGHT.
__device__ inline float3
mis_bsdf_hit_light(float3 prev_albedo, float3 ray_dir, float3 light_normal, float hit_t, float3 light_emission,
                   float light_area, int num_lights, float3 surface_normal) {
    float cos_bsdf = dot(surface_normal, ray_dir);
    if (cos_bsdf <= 0.f) return make_float3(0, 0, 0);

    float pdf_bsdf = cos_bsdf / (float)M_PI;
    float cos_l = fabsf(dot(light_normal, ray_dir * -1.f));
    float d2 = hit_t * hit_t;
    float pdf_light = cos_l / (d2 * light_area) / (float)num_lights;
    float w = power_heuristic(pdf_bsdf, pdf_light);
    float3 brdf = prev_albedo * (1.f / (float)M_PI);
    return vmul(brdf, light_emission) * (cos_bsdf * w / pdf_bsdf);
}

// Path tracing kernel — MIS direct lighting + unbiased indirect

__global__ void
pathtrace_kernel(float4* accum, uint32_t* framebuffer, int width, int height, int frame, Camera cam,
                 const Material* mats, const Instance* instances, int num_instances, const AreaLight* lights,
                 int num_lights, float3* albedo_buf, float3* normal_buf, uint32_t* box_hit_count,
                 uint32_t* tri_hit_count, int max_bounces) {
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
    bool prev_was_delta = true;  // camera ray counts as delta (no MIS to handle it)
    float3 prev_albedo = make_float3(0, 0, 0);
    float3 prev_normal = make_float3(0, 0, 0);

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
            ray = make_ray(ray.origin + ray.dir * (hit.t + RAY_EPSILON), ray.dir);
            continue;
        }
        if (back_face) n = -n;

        float3 hit_pos = ray.origin + ray.dir * hit.t;

        if (bounce == 0) {
            first_albedo = mat.albedo;
            first_normal = n;
        }

        // Emission handling:
        // - Delta (specular/camera) → count emission directly
        // - Diffuse → MIS BSDF weight (light sample was already counted at prev bounce)
        if (mat.type == MAT_LIGHT) {
            if (prev_was_delta) {
                color += vmul(throughput, mat.emission);
            } else if (num_lights > 0) {
                // Find the area of the light that was hit (search lights array)
                float light_area = lights[0].area;  // TODO: match by emission for multi-light
                for (int li = 0; li < num_lights; li++) {
                    float3 d = lights[li].emission - mat.emission;
                    if (dot(d, d) < 0.01f) {
                        light_area = lights[li].area;
                        break;
                    }
                }
                color += vmul(throughput, mis_bsdf_hit_light(prev_albedo, ray.dir, n, hit.t, mat.emission, light_area,
                                                             num_lights, prev_normal));
            }
            break;
        }

        if (mat.type == MAT_DIFFUSE) {
            color += vmul(throughput, mis_sample_light(hit_pos, n, mat.albedo, lights, num_lights, instances,
                                                       num_instances, mats, local_box, local_tri, rng));
            prev_albedo = mat.albedo;
            prev_normal = n;
            throughput = vmul(throughput, mat.albedo);
            ray = make_ray(hit_pos + n * RAY_EPSILON, sample_hemisphere_cosine(n, rng));
            prev_was_delta = false;
        } else if (mat.type == MAT_MIRROR) {
            throughput = vmul(throughput, mat.albedo);
            ray = make_ray(hit_pos + n * RAY_EPSILON, reflect(ray.dir, n));
            prev_was_delta = true;
        } else if (mat.type == MAT_GLASS) {
            float ior = GLASS_IOR;
            float roughness = GLASS_ROUGHNESS;
            bool entering = dot(ray.dir, hit.normal) < 0;
            float eta = entering ? (1.0f / ior) : ior;
            float3 refracted;
            float cos_theta = fminf(fabsf(dot(ray.dir, n)), 1.0f);
            float fresnel = schlick(cos_theta, ior);

            if (!refract(ray.dir, n, eta, refracted) || rng.next() < fresnel) {
                float3 d = reflect(ray.dir, n);
                d = normalize(d + sample_hemisphere_cosine(d, rng) * roughness);
                ray = make_ray(hit_pos + n * RAY_EPSILON, d);
            } else {
                float3 d = normalize(refracted);
                d = normalize(d + sample_hemisphere_cosine(d, rng) * roughness);
                ray = make_ray(hit_pos - n * RAY_EPSILON, d);
            }
            throughput = vmul(throughput, mat.albedo);
            prev_was_delta = true;
        } else if (mat.type == MAT_PLASTIC) {
            // Dielectric Fresnel coat (white specular) over colored diffuse
            float cos_theta = fminf(fabsf(dot(ray.dir, n)), 1.0f);
            float fresnel = schlick(cos_theta, PLASTIC_IOR);
            if (rng.next() < fresnel) {
                // Specular reflection (white, slightly rough)
                float3 d = reflect(ray.dir, n);
                d = normalize(d + sample_hemisphere_cosine(d, rng) * PLASTIC_ROUGHNESS);
                ray = make_ray(hit_pos + n * RAY_EPSILON, d);
                // No color — specular reflection is white for dielectrics
                prev_was_delta = true;  // glossy specular, treat as delta
            } else {
                // Diffuse (colored) — MIS light sample, same as MAT_DIFFUSE
                color += vmul(throughput, mis_sample_light(hit_pos, n, mat.albedo, lights, num_lights, instances,
                                                           num_instances, mats, local_box, local_tri, rng));
                prev_albedo = mat.albedo;
                prev_normal = n;
                throughput = vmul(throughput, mat.albedo);
                ray = make_ray(hit_pos + n * RAY_EPSILON, sample_hemisphere_cosine(n, rng));
                prev_was_delta = false;
            }
        } else if (mat.type == MAT_METAL) {
            // Metallic reflection: colored by albedo (unlike dielectric white reflection)
            // Schlick Fresnel with high base reflectivity from albedo color
            float roughness = METAL_ROUGHNESS;
            float cos_theta = fminf(fabsf(dot(ray.dir, n)), 1.0f);
            float3 f0 = mat.albedo;  // metals: F0 = albedo color
            // Schlick per-channel: F = F0 + (1-F0)*(1-cos)^5
            float one_minus_cos5 = powf(1.0f - cos_theta, 5.0f);
            float3 fresnel = f0 + (make_float3(1, 1, 1) - f0) * one_minus_cos5;
            throughput = vmul(throughput, fresnel);
            float3 d = reflect(ray.dir, n);
            d = normalize(d + sample_hemisphere_cosine(d, rng) * roughness);
            ray = make_ray(hit_pos + n * RAY_EPSILON, d);
            prev_was_delta = true;
        }

        if (bounce >= 3) {
            float p = fmaxf(throughput.x, fmaxf(throughput.y, throughput.z));
            if (rng.next() > p) break;
            throughput = throughput * (1.0f / p);
        }
    }

    // Firefly clamp
    color.x = fminf(color.x, FIREFLY_CLAMP);
    color.y = fminf(color.y, FIREFLY_CLAMP);
    color.z = fminf(color.z, FIREFLY_CLAMP);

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
    framebuffer[idx] = float3_to_abgr8(make_float3(acc.x, acc.y, acc.z));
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
    framebuffer[i] = float3_to_abgr8(input[i]);
}

// Debug visualization kernels in debug.hip

