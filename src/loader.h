#pragma once
#include "math.h"
#include "scene.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// Minimal OBJ loader — parses only "v" and "f" lines.
// Handles "f v", "f v/t", "f v//n", "f v/t/n" by stripping extras.
// Triangulates quads (4-vertex faces) by fan decomposition.
// Returns true on success; caller owns the allocated array.

static bool load_obj(Arena *arena, const char *path, Triangle *&tris, int &num_tris, uint32_t mat_id) {
    FILE *f = fopen(path, "r");
    if (!f) {
        fprintf(stderr, "load_obj: cannot open '%s'\n", path);
        return false;
    }

    std::vector<float3> verts;
    std::vector<Triangle> faces;

    char line[512];
    while (fgets(line, sizeof(line), f)) {
        if (line[0] == 'v' && line[1] == ' ') {
            float x, y, z;
            if (sscanf(line + 2, "%f %f %f", &x, &y, &z) == 3)
                verts.push_back(make_float3(x, y, z));
        } else if (line[0] == 'f' && line[1] == ' ') {
            // Parse up to 4 vertex indices (1-based, strip /t and /t/n suffixes)
            int idx[4];
            int n = 0;
            const char *p = line + 2;
            while (*p && n < 4) {
                while (*p == ' ' || *p == '\t') p++;
                if (!*p || *p == '\n' || *p == '\r') break;
                idx[n++] = atoi(p);      // atoi stops at '/' or whitespace
                // advance past this token
                while (*p && *p != ' ' && *p != '\t' && *p != '\n' && *p != '\r') p++;
            }
            if (n < 3) continue;
            // Convert 1-based to 0-based, support negative indices
            for (int i = 0; i < n; i++) {
                if (idx[i] < 0) idx[i] = (int)verts.size() + idx[i];
                else             idx[i] -= 1;
            }
            // Fan triangulation (handles quads and higher-poly faces)
            for (int i = 1; i + 1 < n; i++) {
                Triangle t;
                t.v0 = verts[idx[0]];
                t.v1 = verts[idx[i]];
                t.v2 = verts[idx[i + 1]];
                t.mat_id = mat_id;
                faces.push_back(t);
            }
        }
    }
    fclose(f);

    num_tris = (int)faces.size();
    tris = ArenaPush<Triangle>(arena, num_tris);
    memcpy(tris, faces.data(), num_tris * sizeof(Triangle));

    printf("load_obj: '%s' -> %d vertices, %d triangles\n",
           path, (int)verts.size(), num_tris);
    return true;
}

// Apply uniform scale + translation to all triangle vertices.
static void transform_obj(Triangle *tris, int num_tris, float scale, float3 translate) {
    for (int i = 0; i < num_tris; i++) {
        tris[i].v0 = tris[i].v0 * scale + translate;
        tris[i].v1 = tris[i].v1 * scale + translate;
        tris[i].v2 = tris[i].v2 * scale + translate;
    }
}
