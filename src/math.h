#pragma once
#include <hip/hip_runtime.h>

#include <cmath>

// float3 operators (float3/make_float3 already defined by HIP)

__host__ __device__ inline float3
operator+(float3 a, float3 b) {
    return make_float3(a.x + b.x, a.y + b.y, a.z + b.z);
}
__host__ __device__ inline float3
operator-(float3 a, float3 b) {
    return make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
}
__host__ __device__ inline float3
operator-(float3 a) {
    return make_float3(-a.x, -a.y, -a.z);
}
__host__ __device__ inline float3
operator*(float3 a, float s) {
    return make_float3(a.x * s, a.y * s, a.z * s);
}
__host__ __device__ inline float3
operator*(float s, float3 a) {
    return make_float3(a.x * s, a.y * s, a.z * s);
}
__host__ __device__ inline float3
vmul(float3 a, float3 b) {
    return make_float3(a.x * b.x, a.y * b.y, a.z * b.z);
}
__host__ __device__ inline float
dot(float3 a, float3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
__host__ __device__ inline float3
cross(float3 a, float3 b) {
    return make_float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
__host__ __device__ inline float
length(float3 v) {
    return sqrtf(dot(v, v));
}
__host__ __device__ inline float3
normalize(float3 v) {
    return v * rsqrtf(dot(v, v));
}
__host__ __device__ inline float3
fminf3(float3 a, float3 b) {
    return make_float3(fminf(a.x, b.x), fminf(a.y, b.y), fminf(a.z, b.z));
}
__host__ __device__ inline float3
fmaxf3(float3 a, float3 b) {
    return make_float3(fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z));
}

__host__ __device__ inline float3
reflect(float3 v, float3 n) {
    return v - n * (2.0f * dot(v, n));
}

__host__ __device__ inline bool
refract(float3 v, float3 n, float eta, float3& out) {
    float cosi = -dot(v, n);
    float sin2t = eta * eta * (1.0f - cosi * cosi);
    if (sin2t > 1.0f) return false;
    out = v * eta + n * (eta * cosi - sqrtf(1.0f - sin2t));
    return true;
}

__host__ __device__ inline float
schlick(float cosine, float ior) {
    float r0 = (1.0f - ior) / (1.0f + ior);
    r0 *= r0;
    return r0 + (1.0f - r0) * powf(1.0f - cosine, 5.0f);
}

// ─── 4x4 matrix (row-major) ────────────────────────────────────────────────

struct float4x4 {
    float m[4][4];
};

__host__ __device__ inline float4x4
mat4_identity() {
    float4x4 r = {};
    r.m[0][0] = r.m[1][1] = r.m[2][2] = r.m[3][3] = 1.f;
    return r;
}

__host__ __device__ inline float4x4
mat4_translate(float tx, float ty, float tz) {
    float4x4 r = mat4_identity();
    r.m[0][3] = tx;
    r.m[1][3] = ty;
    r.m[2][3] = tz;
    return r;
}

__host__ __device__ inline float4x4
mat4_scale(float sx, float sy, float sz) {
    float4x4 r = {};
    r.m[0][0] = sx;
    r.m[1][1] = sy;
    r.m[2][2] = sz;
    r.m[3][3] = 1.f;
    return r;
}

__host__ __device__ inline float4x4
mat4_rotate_y(float deg) {
    float rad = deg * (float)M_PI / 180.f;
    float c = cosf(rad), s = sinf(rad);
    float4x4 r = mat4_identity();
    r.m[0][0] = c;
    r.m[0][2] = s;
    r.m[2][0] = -s;
    r.m[2][2] = c;
    return r;
}

__host__ __device__ inline float4x4
mat4_mul(const float4x4& a, const float4x4& b) {
    float4x4 r = {};
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++)
            for (int k = 0; k < 4; k++) r.m[i][j] += a.m[i][k] * b.m[k][j];
    return r;
}

// Transform point (w=1): applies full translation + rotation + scale
__host__ __device__ inline float3
mul_point(const float4x4& m, float3 p) {
    return make_float3(m.m[0][0] * p.x + m.m[0][1] * p.y + m.m[0][2] * p.z + m.m[0][3],
                       m.m[1][0] * p.x + m.m[1][1] * p.y + m.m[1][2] * p.z + m.m[1][3],
                       m.m[2][0] * p.x + m.m[2][1] * p.y + m.m[2][2] * p.z + m.m[2][3]);
}

// Transform direction (w=0): rotation + scale only, no translation
__host__ __device__ inline float3
mul_dir(const float4x4& m, float3 d) {
    return make_float3(m.m[0][0] * d.x + m.m[0][1] * d.y + m.m[0][2] * d.z,
                       m.m[1][0] * d.x + m.m[1][1] * d.y + m.m[1][2] * d.z,
                       m.m[2][0] * d.x + m.m[2][1] * d.y + m.m[2][2] * d.z);
}

// Transform normal: uses transpose of the matrix (pass world_to_model for correct normals)
__host__ __device__ inline float3
mul_normal(const float4x4& m, float3 n) {
    return make_float3(m.m[0][0] * n.x + m.m[1][0] * n.y + m.m[2][0] * n.z,
                       m.m[0][1] * n.x + m.m[1][1] * n.y + m.m[2][1] * n.z,
                       m.m[0][2] * n.x + m.m[1][2] * n.y + m.m[2][2] * n.z);
}

// General 4x4 inverse (cofactor method, CPU only — used at scene build time)
static inline float4x4
mat4_inverse(const float4x4& m) {
    const float* s = &m.m[0][0];
    float inv[16], det;

    inv[0] = s[5] * s[10] * s[15] - s[5] * s[11] * s[14] - s[9] * s[6] * s[15] + s[9] * s[7] * s[14] +
             s[13] * s[6] * s[11] - s[13] * s[7] * s[10];
    inv[4] = -s[4] * s[10] * s[15] + s[4] * s[11] * s[14] + s[8] * s[6] * s[15] - s[8] * s[7] * s[14] -
             s[12] * s[6] * s[11] + s[12] * s[7] * s[10];
    inv[8] = s[4] * s[9] * s[15] - s[4] * s[11] * s[13] - s[8] * s[5] * s[15] + s[8] * s[7] * s[13] +
             s[12] * s[5] * s[11] - s[12] * s[7] * s[9];
    inv[12] = -s[4] * s[9] * s[14] + s[4] * s[10] * s[13] + s[8] * s[5] * s[14] - s[8] * s[6] * s[13] -
              s[12] * s[5] * s[10] + s[12] * s[6] * s[9];
    inv[1] = -s[1] * s[10] * s[15] + s[1] * s[11] * s[14] + s[9] * s[2] * s[15] - s[9] * s[3] * s[14] -
             s[13] * s[2] * s[11] + s[13] * s[3] * s[10];
    inv[5] = s[0] * s[10] * s[15] - s[0] * s[11] * s[14] - s[8] * s[2] * s[15] + s[8] * s[3] * s[14] +
             s[12] * s[2] * s[11] - s[12] * s[3] * s[10];
    inv[9] = -s[0] * s[9] * s[15] + s[0] * s[11] * s[13] + s[8] * s[1] * s[15] - s[8] * s[3] * s[13] -
             s[12] * s[1] * s[11] + s[12] * s[3] * s[9];
    inv[13] = s[0] * s[9] * s[14] - s[0] * s[10] * s[13] - s[8] * s[1] * s[14] + s[8] * s[2] * s[13] +
              s[12] * s[1] * s[10] - s[12] * s[2] * s[9];
    inv[2] = s[1] * s[6] * s[15] - s[1] * s[7] * s[14] - s[5] * s[2] * s[15] + s[5] * s[3] * s[14] +
             s[13] * s[2] * s[7] - s[13] * s[3] * s[6];
    inv[6] = -s[0] * s[6] * s[15] + s[0] * s[7] * s[14] + s[4] * s[2] * s[15] - s[4] * s[3] * s[14] -
             s[12] * s[2] * s[7] + s[12] * s[3] * s[6];
    inv[10] = s[0] * s[5] * s[15] - s[0] * s[7] * s[13] - s[4] * s[1] * s[15] + s[4] * s[3] * s[13] +
              s[12] * s[1] * s[7] - s[12] * s[3] * s[5];
    inv[14] = -s[0] * s[5] * s[14] + s[0] * s[6] * s[13] + s[4] * s[1] * s[14] - s[4] * s[2] * s[13] -
              s[12] * s[1] * s[6] + s[12] * s[2] * s[5];
    inv[3] = -s[1] * s[6] * s[11] + s[1] * s[7] * s[10] + s[5] * s[2] * s[11] - s[5] * s[3] * s[10] -
             s[9] * s[2] * s[7] + s[9] * s[3] * s[6];
    inv[7] = s[0] * s[6] * s[11] - s[0] * s[7] * s[10] - s[4] * s[2] * s[11] + s[4] * s[3] * s[10] +
             s[8] * s[2] * s[7] - s[8] * s[3] * s[6];
    inv[11] = -s[0] * s[5] * s[11] + s[0] * s[7] * s[9] + s[4] * s[1] * s[11] - s[4] * s[3] * s[9] -
              s[8] * s[1] * s[7] + s[8] * s[3] * s[5];
    inv[15] = s[0] * s[5] * s[10] - s[0] * s[6] * s[9] - s[4] * s[1] * s[10] + s[4] * s[2] * s[9] + s[8] * s[1] * s[6] -
              s[8] * s[2] * s[5];

    det = s[0] * inv[0] + s[1] * inv[4] + s[2] * inv[8] + s[3] * inv[12];
    float inv_det = 1.0f / det;

    float4x4 r;
    for (int i = 0; i < 16; i++) (&r.m[0][0])[i] = inv[i] * inv_det;
    return r;
}

// Convenience: build model_to_world from translate + rotate_y + uniform scale
static inline float4x4
mat4_trs(float3 translate, float rot_y_deg, float scale) {
    return mat4_mul(mat4_translate(translate.x, translate.y, translate.z),
                    mat4_mul(mat4_rotate_y(rot_y_deg), mat4_scale(scale, scale, scale)));
}
