#pragma once
#include "math.h"
#include "scene.h"
#include "arena.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// Minimal OBJ loader — parses "v", "vn", and "f" lines.
// Handles "f v", "f v/t", "f v//n", "f v/t/n" by parsing vertex and normal indices.
// Triangulates quads (4-vertex faces) by fan decomposition.
// Interpolates per-vertex normals; falls back to face normal if normals are absent.

// Parse one face token "v", "v/t", "v//n", or "v/t/n" and extract vertex and normal index.
static inline void parse_face_token(const char *tok, int &vi, int &ni) {
    vi = atoi(tok);
    ni = 0;
    const char *s1 = strchr(tok, '/');
    if (s1) {
        const char *s2 = strchr(s1 + 1, '/');
        if (s2)
            ni = atoi(s2 + 1);  // v//n or v/t/n
        // v/t has no second slash — ni stays 0
    }
}

static bool load_obj(Arena *arena, const char *path, Triangle *&tris, int &num_tris, uint32_t mat_id) {
    FILE *f = fopen(path, "r");
    if (!f) {
        fprintf(stderr, "load_obj: cannot open '%s'\n", path);
        return false;
    }

    std::vector<float3> verts;
    std::vector<float3> normals;
    std::vector<Triangle> faces;

    char line[512];
    while (fgets(line, sizeof(line), f)) {
        if (line[0] == 'v' && line[1] == 'n' && line[2] == ' ') {
            float x, y, z;
            if (sscanf(line + 3, "%f %f %f", &x, &y, &z) == 3)
                normals.push_back(make_float3(x, y, z));
        } else if (line[0] == 'v' && line[1] == ' ') {
            float x, y, z;
            if (sscanf(line + 2, "%f %f %f", &x, &y, &z) == 3)
                verts.push_back(make_float3(x, y, z));
        } else if (line[0] == 'f' && line[1] == ' ') {
            int vi[4], ni[4];
            int n = 0;
            const char *p = line + 2;
            char tok[64];
            while (*p && n < 4) {
                while (*p == ' ' || *p == '\t') p++;
                if (!*p || *p == '\n' || *p == '\r') break;
                int ti = 0;
                while (*p && *p != ' ' && *p != '\t' && *p != '\n' && *p != '\r' && ti < 63)
                    tok[ti++] = *p++;
                tok[ti] = '\0';
                parse_face_token(tok, vi[n], ni[n]);
                n++;
            }
            if (n < 3) continue;
            // Convert 1-based to 0-based, support negative indices
            for (int i = 0; i < n; i++) {
                if (vi[i] < 0) vi[i] = (int)verts.size() + vi[i];
                else            vi[i] -= 1;
                if (ni[i] < 0) ni[i] = (int)normals.size() + ni[i];
                else if (ni[i] > 0) ni[i] -= 1;
                else ni[i] = -1;  // no normal specified
            }
            // Fan triangulation
            for (int i = 1; i + 1 < n; i++) {
                Triangle t;
                t.v0 = verts[vi[0]];
                t.v1 = verts[vi[i]];
                t.v2 = verts[vi[i + 1]];
                // Per-vertex normals (fall back to face normal if absent)
                float3 face_n = normalize(cross(t.v1 - t.v0, t.v2 - t.v0));
                t.n0 = (ni[0] >= 0)     ? normals[ni[0]]     : face_n;
                t.n1 = (ni[i] >= 0)     ? normals[ni[i]]     : face_n;
                t.n2 = (ni[i+1] >= 0)   ? normals[ni[i+1]]   : face_n;
                t.mat_id = mat_id;
                faces.push_back(t);
            }
        }
    }
    fclose(f);

    num_tris = (int)faces.size();
    tris = ArenaPush<Triangle>(arena, num_tris);
    memcpy(tris, faces.data(), num_tris * sizeof(Triangle));

    printf("load_obj: '%s' -> %d vertices, %d normals, %d triangles\n",
           path, (int)verts.size(), (int)normals.size(), num_tris);
    return true;
}

// Rotate a vector around Y axis by angle (radians).
static inline float3 rotate_y(float3 v, float c, float s) {
    return make_float3(v.x * c + v.z * s, v.y, -v.x * s + v.z * c);
}

// Apply Y-axis rotation + uniform scale + translation to all triangle vertices and normals.
static void transform_obj(Triangle *tris, int num_tris, float scale, float3 translate,
                           float rot_y_deg = 0.f) {
    float rad = rot_y_deg * (float)M_PI / 180.f;
    float c = cosf(rad), s = sinf(rad);
    for (int i = 0; i < num_tris; i++) {
        tris[i].v0 = rotate_y(tris[i].v0, c, s) * scale + translate;
        tris[i].v1 = rotate_y(tris[i].v1, c, s) * scale + translate;
        tris[i].v2 = rotate_y(tris[i].v2, c, s) * scale + translate;
        tris[i].n0 = rotate_y(tris[i].n0, c, s);
        tris[i].n1 = rotate_y(tris[i].n1, c, s);
        tris[i].n2 = rotate_y(tris[i].n2, c, s);
    }
}
