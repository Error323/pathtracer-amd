// L(x) = sinc(x) * sinc(x/3) for |x| < 3, else 0.
__device__ inline f32
lanczos3(f32 x) {
    if (x < 0.f) x = -x;
    if (x < 1e-6f) return 1.f;
    if (x >= 3.f) return 0.f;
    f32 px = (f32)M_PI * x;
    return 3.f * sinf(px) * sinf(px / 3.f) / (px * px);
}

// 6×6 = 36 taps. Filters in linear HDR, then tonemaps+gamma+packs at write.
template <typename SrcT>
__device__ inline float3
lanczos3_sample_hdr(const SrcT* src, s32 sw, s32 sh, f32 u, f32 v) {
    s32 u0 = (s32)floorf(u);
    s32 v0 = (s32)floorf(v);
    f32 wx[6], wy[6];
    for (s32 k = 0; k < 6; k++) {
        wx[k] = lanczos3(u - (f32)(u0 + k - 2));
        wy[k] = lanczos3(v - (f32)(v0 + k - 2));
    }

    float3 c = make_float3(0, 0, 0);
    f32 wsum = 0.f;
    for (s32 j = 0; j < 6; j++) {
        s32 sy = v0 + j - 2;
        if (sy < 0) sy = 0;
        if (sy > sh - 1) sy = sh - 1;
        for (s32 i = 0; i < 6; i++) {
            s32 sx = u0 + i - 2;
            if (sx < 0) sx = 0;
            if (sx > sw - 1) sx = sw - 1;
            f32 w = wx[i] * wy[j];
            SrcT p = src[sy * sw + sx];
            c.x += p.x * w;
            c.y += p.y * w;
            c.z += p.z * w;
            wsum += w;
        }
    }
    f32 inv = 1.f / wsum;
    c.x *= inv; c.y *= inv; c.z *= inv;
    if (c.x < 0.f) c.x = 0.f;
    if (c.y < 0.f) c.y = 0.f;
    if (c.z < 0.f) c.z = 0.f;
    return c;
}

__global__ void
upscale_lanczos3_f4_kernel(const float4* src, u32* dst, s32 sw, s32 sh, s32 dw, s32 dh) {
    s32 x = blockIdx.x * blockDim.x + threadIdx.x;
    s32 y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dw || y >= dh) return;
    f32 u = (x + 0.5f) * (f32)sw / (f32)dw - 0.5f;
    f32 v = (y + 0.5f) * (f32)sh / (f32)dh - 0.5f;
    float3 c = lanczos3_sample_hdr(src, sw, sh, u, v);
    dst[y * dw + x] = float3_to_abgr8(c);
}

__global__ void
upscale_lanczos3_f3_kernel(const float3* src, u32* dst, s32 sw, s32 sh, s32 dw, s32 dh) {
    s32 x = blockIdx.x * blockDim.x + threadIdx.x;
    s32 y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dw || y >= dh) return;
    f32 u = (x + 0.5f) * (f32)sw / (f32)dw - 0.5f;
    f32 v = (y + 0.5f) * (f32)sh / (f32)dh - 0.5f;
    float3 c = lanczos3_sample_hdr(src, sw, sh, u, v);
    dst[y * dw + x] = float3_to_abgr8(c);
}
