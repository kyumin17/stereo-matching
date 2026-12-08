// Graph of the regions of a triangle mesh, and the mesh that is torn between regions at different depths.
// Plain C interface for ctypes; region_stereo.py compiles this file on first use.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif

// Mesh edges between two regions. tris (T, 3), region (T,): of the triangles; V: number of vertices.
// seams (<= 3 * T / 2, 4): corners (3 * triangle + corner number) u, v on one side and u, v on the other side, u -> v
// follows the winding of the first triangle. Returns their number.
API int32_t find_seams(const int32_t* tris, const int32_t* region, int32_t T, int32_t V, int32_t* seams) {
    const auto next = [](int c) { return c % 3 == 2 ? c - 2 : c + 1; };
    const auto low = [&](int c) { return std::min(tris[c], tris[next(c)]); };
    const auto high = [&](int c) { return std::max(tris[c], tris[next(c)]); };
    std::vector<int> start(V + 1, 0), edges(3 * (size_t)T);  // the edges c -> next(c), by their lower vertex
    for (int c = 0; c < 3 * T; c++) start[low(c) + 1]++;
    for (int v = 0; v < V; v++) start[v + 1] += start[v];
    std::vector<int> pos(start.begin(), start.end() - 1);
    for (int c = 0; c < 3 * T; c++) edges[pos[low(c)]++] = c;

    int n = 0;
    for (int v = 0; v < V; v++)
        for (int i = start[v]; i < start[v + 1]; i++)
            for (int j = i + 1; j < start[v + 1]; j++) {
                const int a = edges[i], b = edges[j];
                if (high(a) != high(b)) continue;
                if (region[a / 3] != region[b / 3]) {
                    const bool same = tris[a] == tris[b];  // normally the triangles run along it in opposite directions
                    const int32_t s[4] = {a, next(a), same ? b : next(b), same ? next(b) : b};
                    std::copy(s, s + 4, seams + 4 * (size_t)n++);
                }
                break;
            }
    return n;
}

// Regions and their neighbours. src (V, 2); image (3, H, W); seams (S, 4) from find_seams; R: number of regions.
// area (T,): of the triangles. centre (R, 2): centres of gravity. edges (<= S, 2): touching regions. w: exp(-colour
// difference / its median), at least 0.1; the colour of a region is the mean over the centres of its triangles.
// border: length of the common boundary / mean. Returns the number of edges.
API int32_t region_graph(const float* src, const int32_t* tris, const int32_t* region, int32_t T, int32_t R,
                         const int32_t* seams, int32_t S, const float* image, int32_t H, int32_t W, float* area,
                         float* centre, int32_t* edges, float* w, float* border) {
    std::vector<double> sum(6 * (size_t)R, 0.0);  // area, x, y, colour
    for (int t = 0; t < T; t++) {
        const float *a = src + 2 * tris[3 * t], *b = src + 2 * tris[3 * t + 1], *c = src + 2 * tris[3 * t + 2];
        const double bx = (double)b[0] - a[0], by = (double)b[1] - a[1], cx = (double)c[0] - a[0], cy = (double)c[1] - a[1];
        area[t] = std::max((float)(std::fabs(bx * cy - by * cx) / 2), 1e-3f);
        const double x = ((double)a[0] + b[0] + c[0]) / 3, y = ((double)a[1] + b[1] + c[1]) / 3;
        const int px = std::clamp((int)std::nearbyint(x), 0, W - 1), py = std::clamp((int)std::nearbyint(y), 0, H - 1);
        double* s = &sum[6 * (size_t)region[t]];
        s[0] += area[t];
        s[1] += area[t] * x;
        s[2] += area[t] * y;
        for (int k = 0; k < 3; k++) s[3 + k] += area[t] * image[((size_t)k * H + py) * W + px];
    }
    for (int r = 0; r < R; r++) {
        double* s = &sum[6 * (size_t)r];
        for (int k = 1; k < 6; k++) s[k] /= s[0];
        centre[2 * r] = (float)s[1];
        centre[2 * r + 1] = (float)s[2];
    }

    std::vector<std::pair<int64_t, float>> parts(S);  // pair of regions, length
    for (int i = 0; i < S; i++) {
        const int32_t* s = seams + 4 * (size_t)i;
        const int64_t a = region[s[0] / 3], b = region[s[2] / 3];
        const float *u = src + 2 * tris[s[0]], *v = src + 2 * tris[s[1]];
        parts[i] = {std::min(a, b) * R + std::max(a, b), std::hypot(u[0] - v[0], u[1] - v[1])};
    }
    std::sort(parts.begin(), parts.end());
    int E = 0;
    double total = 0;
    for (int i = 0; i < S; i++) {
        if (i == 0 || parts[i].first != parts[i - 1].first) {
            const int a = (int)(parts[i].first / R), b = (int)(parts[i].first % R);
            edges[2 * E] = a;
            edges[2 * E + 1] = b;
            double jump = 0;
            for (int k = 3; k < 6; k++) jump += std::fabs(sum[6 * (size_t)a + k] - sum[6 * (size_t)b + k]) / 3;
            w[E] = (float)jump;
            border[E++] = 0;
        }
        border[E - 1] += parts[i].second;
        total += parts[i].second;
    }
    if (E == 0) return 0;
    std::vector<float> jumps(w, w + E);
    std::nth_element(jumps.begin(), jumps.begin() + (E - 1) / 2, jumps.end());
    const float median = std::max(jumps[(E - 1) / 2], 1e-3f);
    for (int e = 0; e < E; e++) {
        w[e] = std::max(std::exp(-w[e] / median), 0.1f);
        border[e] = (float)(border[e] * E / total);
    }
    return E;
}

// Join the regions into a mesh, torn where they disagree: around every vertex, the disparities of its regions are
// sorted and split wherever the gap exceeds ``weld``. Every group gets its own copy of the vertex, at its mean disparity.
// disp (R,): of the regions. Output: out_src (<= 3 * T, 2), out_d (<= 3 * T,), out_tris (T, 3), gaps (<= 2 * S, 3):
// triangles across the tears. Returns the number of vertices.
API int32_t weld(const float* src, const int32_t* tris, const int32_t* region, int32_t T, int32_t V,
                 const int32_t* seams, int32_t S, const float* disp, float weld, float* out_src, float* out_d,
                 int32_t* out_tris, int32_t* gaps, int32_t* n_gaps) {
    std::vector<int> start(V + 1, 0), corners(3 * (size_t)T);  // the corners at every vertex
    for (int c = 0; c < 3 * T; c++) start[tris[c] + 1]++;
    for (int v = 0; v < V; v++) start[v + 1] += start[v];
    std::vector<int> pos(start.begin(), start.end() - 1);
    for (int c = 0; c < 3 * T; c++) corners[pos[tris[c]]++] = c;

    int G = 0;
    for (int v = 0; v < V; v++) {
        int *first = corners.data() + start[v], *last = corners.data() + start[v + 1];
        std::sort(first, last, [&](int a, int b) {  // by disparity, the corners of one region together
            const int r = region[a / 3], s = region[b / 3];
            return disp[r] != disp[s] ? disp[r] < disp[s] : r < s;
        });
        double sum = 0;
        int count = 0, previous = -1;  // regions in the group; last region
        for (int* c = first; c < last; c++) {
            const int r = region[*c / 3];
            if (r != previous) {
                if (previous < 0 || disp[r] - disp[previous] > weld) {
                    if (count) out_d[G - 1] = (float)(sum / count);
                    out_src[2 * G] = src[2 * v];
                    out_src[2 * G + 1] = src[2 * v + 1];
                    G++;
                    sum = count = 0;
                }
                sum += disp[r];
                count++;
                previous = r;
            }
            out_tris[*c] = G - 1;
        }
        if (count) out_d[G - 1] = (float)(sum / count);
    }

    int n = 0;
    const auto add = [&](int a, int b, int c) {
        gaps[3 * n] = a;
        gaps[3 * n + 1] = b;
        gaps[3 * n++ + 2] = c;
    };
    for (int i = 0; i < S; i++) {
        const int32_t* s = seams + 4 * (size_t)i;
        const int u1 = out_tris[s[0]], v1 = out_tris[s[1]], u2 = out_tris[s[2]], v2 = out_tris[s[3]];
        if (u1 != u2) add(v1, u1, u2);
        if (v1 != v2) add(v1, u2, v2);
    }
    *n_gaps = n;
    return G;
}
