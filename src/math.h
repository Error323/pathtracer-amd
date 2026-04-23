#pragma once
#include <hip/hip_runtime.h>
#include <cmath>

// float3 operators (float3/make_float3 already defined by HIP)

__host__ __device__ inline float3 operator+(float3 a, float3 b) {
    return make_float3(a.x + b.x, a.y + b.y, a.z + b.z);
}
__host__ __device__ inline float3 operator-(float3 a, float3 b) {
    return make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
}
__host__ __device__ inline float3 operator-(float3 a) {
    return make_float3(-a.x, -a.y, -a.z);
}
__host__ __device__ inline float3 operator*(float3 a, float s) {
    return make_float3(a.x * s, a.y * s, a.z * s);
}
__host__ __device__ inline float3 operator*(float s, float3 a) {
    return make_float3(a.x * s, a.y * s, a.z * s);
}
__host__ __device__ inline float3 vmul(float3 a, float3 b) {
    return make_float3(a.x * b.x, a.y * b.y, a.z * b.z);
}
__host__ __device__ inline float dot(float3 a, float3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
__host__ __device__ inline float3 cross(float3 a, float3 b) {
    return make_float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
__host__ __device__ inline float length(float3 v) {
    return sqrtf(dot(v, v));
}
__host__ __device__ inline float3 normalize(float3 v) {
    return v * rsqrtf(dot(v, v));
}
__host__ __device__ inline float3 fminf3(float3 a, float3 b) {
    return make_float3(fminf(a.x, b.x), fminf(a.y, b.y), fminf(a.z, b.z));
}
__host__ __device__ inline float3 fmaxf3(float3 a, float3 b) {
    return make_float3(fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z));
}

__host__ __device__ inline float3 reflect(float3 v, float3 n) {
    return v - n * (2.0f * dot(v, n));
}

__host__ __device__ inline bool refract(float3 v, float3 n, float eta, float3 &out) {
    float cosi = -dot(v, n);
    float sin2t = eta * eta * (1.0f - cosi * cosi);
    if (sin2t > 1.0f) return false;
    out = v * eta + n * (eta * cosi - sqrtf(1.0f - sin2t));
    return true;
}

__host__ __device__ inline float schlick(float cosine, float ior) {
    float r0 = (1.0f - ior) / (1.0f + ior);
    r0 *= r0;
    return r0 + (1.0f - r0) * powf(1.0f - cosine, 5.0f);
}
