#pragma once

// ─── Ray tracing epsilons ───────────────────────────────────────────────────
constexpr float RAY_EPSILON      = 1e-4f;  // minimum hit distance / self-intersection offset
constexpr float RAY_DEGEN_EPS    = 1e-7f;  // degenerate triangle / axis threshold
constexpr float SHADOW_BIAS      = 0.01f;  // shadow ray distance tolerance

// ─── Material properties ────────────────────────────────────────────────────
constexpr float GLASS_IOR        = 1.5f;
constexpr float GLASS_ROUGHNESS  = 0.01f;
constexpr float METAL_ROUGHNESS  = 0.02f;
constexpr float PLASTIC_ROUGHNESS = 0.05f;
constexpr float PLASTIC_IOR      = 1.5f;

// ─── Path tracing ───────────────────────────────────────────────────────────
constexpr float FIREFLY_CLAMP    = 10.f;   // per-sample color clamp

// ─── Camera defaults ────────────────────────────────────────────────────────
constexpr float DEFAULT_FOV_DEG  = 60.0f;
constexpr float DEFAULT_FOCUS_DIST = 5.0f;

// ─── ACES tone mapping (Narkowicz 2015) ─────────────────────────────────────
__host__ __device__ inline float3 aces_tonemap(float3 c) {
    return make_float3(
        (c.x * (2.51f * c.x + 0.03f)) / (c.x * (2.43f * c.x + 0.59f) + 0.14f),
        (c.y * (2.51f * c.y + 0.03f)) / (c.y * (2.43f * c.y + 0.59f) + 0.14f),
        (c.z * (2.51f * c.z + 0.03f)) / (c.z * (2.43f * c.z + 0.59f) + 0.14f));
}

__host__ __device__ inline float3 gamma_correct(float3 c) {
    return make_float3(
        powf(fminf(fmaxf(c.x, 0.f), 1.f), 1.f / 2.2f),
        powf(fminf(fmaxf(c.y, 0.f), 1.f), 1.f / 2.2f),
        powf(fminf(fmaxf(c.z, 0.f), 1.f), 1.f / 2.2f));
}

__host__ __device__ inline uint32_t float3_to_abgr8(float3 c) {
    c = gamma_correct(aces_tonemap(c));
    return (0xFFu << 24)
        | ((uint8_t)(c.z * 255.f) << 16)
        | ((uint8_t)(c.y * 255.f) << 8)
        | (uint8_t)(c.x * 255.f);
}
