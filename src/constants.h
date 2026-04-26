// ─── Size macros ────────────────────────────────────────────────────────────
#define KiB(x) ((int64_t)(x) * 1024)
#define MiB(x) ((int64_t)(x) * 1024 * 1024)
#define GiB(x) ((int64_t)(x) * 1024 * 1024 * 1024)

// ─── Ray tracing epsilons ───────────────────────────────────────────────────
constexpr float RAY_EPSILON = 1e-4f;    // minimum hit distance / self-intersection offset
constexpr float RAY_DEGEN_EPS = 1e-7f;  // degenerate triangle / axis threshold
constexpr float SHADOW_BIAS = 0.01f;    // shadow ray distance tolerance

// ─── Material properties ────────────────────────────────────────────────────
constexpr float GLASS_IOR = 1.5f;
constexpr float GLASS_ROUGHNESS = 0.01f;
constexpr float METAL_ROUGHNESS = 0.02f;
constexpr float PLASTIC_ROUGHNESS = 0.05f;
constexpr float PLASTIC_IOR = 1.5f;

// ─── Path tracing ───────────────────────────────────────────────────────────
constexpr float FIREFLY_CLAMP = 10.f;  // per-sample color clamp

// ─── Camera defaults ────────────────────────────────────────────────────────
constexpr float DEFAULT_FOV_DEG = 60.0f;
constexpr float DEFAULT_FOCUS_DIST = 5.0f;

// ─── Arena allocator sizes ──────────────────────────────────────────────────
constexpr int64_t PERMANENT_ARENA_RESERVE = MiB(16);
constexpr int64_t PERMANENT_ARENA_COMMIT = KiB(64);
constexpr int64_t SCRATCH_ARENA_RESERVE = GiB(8);
constexpr int64_t SCRATCH_ARENA_COMMIT = MiB(4);
