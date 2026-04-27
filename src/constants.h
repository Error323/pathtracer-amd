#include <cstdint>

using f64 = double;
using f32 = float;
using s64 = int64_t;
using s32 = int32_t;
using s16 = int16_t;
using s8 = int8_t;
using u64 = uint64_t;
using u32 = uint32_t;
using u16 = uint16_t;
using u8 = uint8_t;
using b32 = bool;

// ─── Size macros ────────────────────────────────────────────────────────────
#define KiB(x) ((s64)(x) * 1024)
#define MiB(x) ((s64)(x) * 1024 * 1024)
#define GiB(x) ((s64)(x) * 1024 * 1024 * 1024)

// ─── Ray tracing epsilons ───────────────────────────────────────────────────
constexpr f32 RAY_EPSILON = 1e-4f;    // minimum hit distance / self-intersection offset
constexpr f32 RAY_DEGEN_EPS = 1e-7f;  // degenerate triangle / axis threshold
constexpr f32 SHADOW_BIAS = 0.01f;    // shadow ray distance tolerance

// ─── Material properties ────────────────────────────────────────────────────
constexpr f32 GLASS_IOR = 1.5f;
constexpr f32 GLASS_ROUGHNESS = 0.01f;
constexpr f32 METAL_ROUGHNESS = 0.02f;
constexpr f32 PLASTIC_ROUGHNESS = 0.05f;
constexpr f32 PLASTIC_IOR = 1.5f;

// ─── Path tracing ───────────────────────────────────────────────────────────
constexpr f32 FIREFLY_CLAMP = 10.f;  // per-sample color clamp

// ─── Camera defaults ────────────────────────────────────────────────────────
constexpr f32 DEFAULT_FOV_DEG = 60.0f;
constexpr f32 DEFAULT_FOCUS_DIST = 5.0f;

// ─── Arena allocator sizes ──────────────────────────────────────────────────
constexpr s64 PERMANENT_ARENA_RESERVE = MiB(64);
constexpr s64 PERMANENT_ARENA_COMMIT = KiB(64);
constexpr s64 SCRATCH_ARENA_RESERVE = GiB(8);
constexpr s64 SCRATCH_ARENA_COMMIT = MiB(4);
