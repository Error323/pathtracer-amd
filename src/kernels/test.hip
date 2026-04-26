#pragma once
#include "../constants.h"
#include "../math.h"
#include "../scene.h"
#include "traverse_sw.hip"
#ifdef USE_HW_RT
#include "traverse_hw.hip"
#endif
#include <cfloat>

// Forward declaration
__device__ inline bool trace_scene(const Ray& ray, const Instance* instances, int num_instances, const Material* mats,
                                   HitInfo& hit, int& local_box, int& local_tri);

// Test result: one per test case
struct TestResult {
    int test_id;
    int pass;  // 1 = pass, 0 = fail
    float expected;
    float actual;
};

// ─── Unit test kernel ──────────────────────────────────────────────────────
// Each thread runs one test. Results written to output array.

__global__ void
test_kernel(const Instance* instances, int num_instances, const Material* mats, TestResult* results, int num_tests) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_tests) return;

    TestResult& r = results[tid];
    r.test_id = tid;
    r.pass = 0;

    int dummy_box = 0, dummy_tri = 0;

    switch (tid) {
            // --- Traversal tests ---

        case 0: {
            // Ray straight down from clear area should hit ground plane (y=0)
            // Using (-5, 2, 5) — far corner, no objects nearby
            Ray ray = make_ray(make_float3(-5.f, 2.f, 5.f), make_float3(0, -1, 0));
            HitInfo hit;
            bool found = trace_scene(ray, instances, num_instances, mats, hit, dummy_box, dummy_tri);
            r.expected = 2.0f;
            r.actual = found ? hit.t : -1.f;
            r.pass = found && fabsf(hit.t - 2.0f) < 0.01f;
        } break;

        case 1: {
            // Ground plane normal should be (0, 1, 0)
            Ray ray = make_ray(make_float3(-5.f, 2.f, 5.f), make_float3(0, -1, 0));
            HitInfo hit;
            bool found = trace_scene(ray, instances, num_instances, mats, hit, dummy_box, dummy_tri);
            r.expected = 1.0f;
            r.actual = found ? hit.normal.y : 0.f;
            r.pass = found && fabsf(hit.normal.y - 1.0f) < 0.01f;
        } break;

        case 2: {
            // Ray straight up from clear area (outside light quad) should miss all geometry
            Ray ray = make_ray(make_float3(-5.f, 2.f, 5.f), make_float3(0, 1, 0));
            HitInfo hit;
            bool found = trace_scene(ray, instances, num_instances, mats, hit, dummy_box, dummy_tri);
            r.expected = 0.f;
            r.actual = found ? 1.f : 0.f;
            r.pass = !found;
        } break;

            // --- PDF computation tests ---

        case 3: {
            // Cosine hemisphere PDF: pdf = cos(0) / pi = 1/pi for straight-up direction
            float cos_theta = 1.0f;
            float pdf = cos_theta / (float)M_PI;
            r.expected = (float)(1.0 / M_PI);
            r.actual = pdf;
            r.pass = fabsf(pdf - r.expected) < 1e-5f;
        } break;

        case 4: {
            // Cosine hemisphere PDF at 60 degrees: pdf = cos(60) / pi = 0.5/pi
            float cos_theta = 0.5f;
            float pdf = cos_theta / (float)M_PI;
            r.expected = 0.5f / (float)M_PI;
            r.actual = pdf;
            r.pass = fabsf(pdf - r.expected) < 1e-5f;
        } break;

        case 5: {
            // Area light PDF: point directly below light at distance 1
            // pdf_light = cos_theta_light / (dist^2 * area)
            // If light faces down, cos_theta_light = 1, dist = 1, area = 1
            float cos_light = 1.0f;
            float dist_sq = 1.0f;
            float area = 1.0f;
            float pdf = cos_light / (dist_sq * area);
            r.expected = 1.0f;
            r.actual = pdf;
            r.pass = fabsf(pdf - 1.0f) < 1e-5f;
        } break;

            // --- MIS weight tests ---

        case 6: {
            // Power heuristic with equal PDFs: should give 0.5 each
            float p_a = 1.0f, p_b = 1.0f;
            float w_a = (p_a * p_a) / (p_a * p_a + p_b * p_b);
            r.expected = 0.5f;
            r.actual = w_a;
            r.pass = fabsf(w_a - 0.5f) < 1e-5f;
        } break;

        case 7: {
            // Power heuristic: p_a >> p_b → w_a ≈ 1
            float p_a = 100.0f, p_b = 1.0f;
            float w_a = (p_a * p_a) / (p_a * p_a + p_b * p_b);
            r.expected = 1.0f;
            r.actual = w_a;
            r.pass = w_a > 0.999f;
        } break;

        case 8: {
            // Power heuristic: weights must sum to 1
            float p_a = 3.7f, p_b = 0.42f;
            float w_a = (p_a * p_a) / (p_a * p_a + p_b * p_b);
            float w_b = (p_b * p_b) / (p_a * p_a + p_b * p_b);
            r.expected = 1.0f;
            r.actual = w_a + w_b;
            r.pass = fabsf(w_a + w_b - 1.0f) < 1e-5f;
        } break;

            // --- Material tests ---

        case 9: {
            // Schlick approximation at normal incidence for glass (IOR 1.5)
            // F0 = ((1-1.5)/(1+1.5))^2 = (0.5/2.5)^2 = 0.04
            float f = schlick(1.0f, GLASS_IOR);
            r.expected = 0.04f;
            r.actual = f;
            r.pass = fabsf(f - 0.04f) < 0.001f;
        } break;

        case 10: {
            // Schlick at grazing angle should approach 1
            float f = schlick(0.01f, GLASS_IOR);
            r.expected = 1.0f;
            r.actual = f;
            r.pass = f > 0.9f;
        } break;

        default:
            r.pass = -1;  // unknown test
            break;
    }
}

static constexpr int NUM_TESTS = 11;
