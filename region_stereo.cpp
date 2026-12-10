// Graph of the regions of a triangle mesh, and the mesh that is torn between regions at different depths.
// Plain C interface for ctypes; region_stereo.py compiles this file on first use.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <numeric>
#include <utility>
#include <vector>

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif

namespace {

// std::ceil and std::floor are function calls without SSE4.1
inline int ceil_int(float x) {
    const int i = (int)x;
    return i + (x > i);
}
inline int floor_int(float x) {
    const int i = (int)x;
    return i - (x < i);
}

// Neighbours of every node, from a list of N pairs
class Neighbours {
public:
    Neighbours(const int32_t* pairs, int N, int V) : start(V + 1, 0), list(2 * (size_t)N) {
        for (int i = 0; i < 2 * N; i++) start[pairs[i] + 1]++;
        for (int v = 0; v < V; v++) start[v + 1] += start[v];
        std::vector<int> pos(start.begin(), start.end() - 1);
        for (int i = 0; i < 2 * N; i++) list[pos[pairs[i]]++] = pairs[i ^ 1];
    }
    const int* begin(int v) const { return list.data() + start[v]; }
    const int* end(int v) const { return list.data() + start[v + 1]; }

private:
    std::vector<int> start, list;
};

// Value at point v of the plane d = a + b * x + c * y through the points ``used``, by weighted least squares. The
// weights fall with the distance, and a small penalty on the slope keeps it sane for points in one line.
float plane_at(const float* src, int v, const std::vector<int>& used, const float* disp) {
    double s = 0, sx = 0, sy = 0, sd = 0, xx = 0, xy = 0, yy = 0, xd = 0, yd = 0;
    for (const int n : used) {
        const double x = src[2 * n] - src[2 * v], y = src[2 * n + 1] - src[2 * v + 1];
        const double w = 1 / (std::sqrt(x * x + y * y) + 1);
        s += w, sx += w * x, sy += w * y, sd += w * disp[n];
        xx += w * x * x, xy += w * x * y, yy += w * y * y, xd += w * x * disp[n], yd += w * y * disp[n];
    }
    const double mx = sx / s, my = sy / s, md = sd / s, ridge = 0.05 * (xx + yy) + 1e-6;
    const double a = xx - s * mx * mx + ridge, b = xy - s * mx * my, c = yy - s * my * my + ridge;
    const double p = xd - s * mx * md, q = yd - s * my * md, det = a * c - b * b;
    return (float)(md - ((c * p - b * q) * mx + (a * q - b * p) * my) / det);
}

// Sides of the points: the lines through a point divide the triangles around it. seams (S, 4): all inner edges, see
// find_seams; is_line(u, v): is this edge a line? Returns a number for every corner (3 * T), equal for one side.
template <class IsLine>
std::vector<int> find_sides(const int32_t* tris, int T, const int32_t* seams, int S, const IsLine& is_line) {
    std::vector<int> side(3 * (size_t)T);
    std::iota(side.begin(), side.end(), 0);
    const auto root = [&](int c) {
        while (side[c] != c) c = side[c] = side[side[c]];
        return c;
    };
    for (int i = 0; i < S; i++) {
        const int32_t* s = seams + 4 * (size_t)i;
        if (is_line(tris[s[0]], tris[s[1]])) continue;
        side[root(s[0])] = root(s[2]);
        side[root(s[1])] = root(s[3]);
    }
    for (int c = 0; c < 3 * T; c++) side[c] = root(c);
    return side;
}

// Triangles across the torn edges among ``seams`` (S, 4), see find_seams: gaps (<= 2 * S, 3). Returns their number.
int add_gaps(const int32_t* seams, int S, const int32_t* out_tris, int32_t* gaps) {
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
    return n;
}

}  // namespace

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

// Regions and their neighbours. src (V, 2); image (H, W, 3); seams (S, 4) from find_seams; R: number of regions.
// area (T,): of the triangles. centre (R, 2): centres of gravity. edges (<= S, 2): touching regions. w: exp(-colour
// difference / its median), at least 0.1; the colour of a region is the mean over the centres of its triangles.
// border: length of the common boundary / mean. Returns the number of edges.
API int32_t region_graph(const float* src, const int32_t* tris, const int32_t* region, int32_t T, int32_t R,
                         const int32_t* seams, int32_t S, const uint8_t* image, int32_t H, int32_t W, float* area,
                         float* centre, int32_t* edges, float* w, float* border) {
    std::vector<double> sum(6 * (size_t)R, 0.0);  // area, x, y, colour
    for (int t = 0; t < T; t++) {
        const float *a = src + 2 * tris[3 * t], *b = src + 2 * tris[3 * t + 1], *c = src + 2 * tris[3 * t + 2];
        const double bx = (double)b[0] - a[0], by = (double)b[1] - a[1];
        const double cx = (double)c[0] - a[0], cy = (double)c[1] - a[1];
        area[t] = std::max((float)(std::fabs(bx * cy - by * cx) / 2), 1e-3f);
        const double x = ((double)a[0] + b[0] + c[0]) / 3, y = ((double)a[1] + b[1] + c[1]) / 3;
        const int px = std::clamp((int)std::nearbyint(x), 0, W - 1), py = std::clamp((int)std::nearbyint(y), 0, H - 1);
        double* s = &sum[6 * (size_t)region[t]];
        s[0] += area[t];
        s[1] += area[t] * x;
        s[2] += area[t] * y;
        for (int k = 0; k < 3; k++) s[3 + k] += area[t] * image[((size_t)py * W + px) * 3 + k] / 255.0;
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

// Edges of the mesh. src (V, 2), tris (T, 3), image (H, W, 3). edges (<= 3 * T, 2): every edge once. w: exp(-colour
// difference of its points / the median), at least 0.1. Returns their number.
API int32_t point_graph(const float* src, const int32_t* tris, int32_t T, int32_t V, const uint8_t* image, int32_t H,
                        int32_t W, int32_t* edges, float* w) {
    // neighbours of every point with a higher number: higher[start[a]..end[a]]
    std::vector<int32_t> start(V + 1, 0), higher(3 * (size_t)T);
    const auto next = [](int c) { return c % 3 == 2 ? c - 2 : c + 1; };
    for (int c = 0; c < 3 * T; c++) start[std::min(tris[c], tris[next(c)]) + 1]++;
    for (int v = 0; v < V; v++) start[v + 1] += start[v];
    std::vector<int32_t> end(start.begin(), start.end() - 1);
    for (int c = 0; c < 3 * T; c++) {
        const int a = std::min(tris[c], tris[next(c)]), b = std::max(tris[c], tris[next(c)]);
        const auto first = higher.begin() + start[a], last = higher.begin() + end[a];
        if (std::find(first, last, b) == last) higher[end[a]++] = b;
    }
    std::vector<const uint8_t*> pixel(V);
    for (int v = 0; v < V; v++) {
        const int x = std::clamp((int)std::nearbyint(src[2 * v]), 0, W - 1);
        const int y = std::clamp((int)std::nearbyint(src[2 * v + 1]), 0, H - 1);
        pixel[v] = image + ((size_t)y * W + x) * 3;
    }
    int E = 0;
    for (int a = 0; a < V; a++)
        for (int i = start[a]; i < end[a]; i++) {
            const int b = higher[i];
            const uint8_t *p = pixel[a], *q = pixel[b];
            edges[2 * E] = a;
            edges[2 * E + 1] = b;
            w[E++] = (std::abs(p[0] - q[0]) + std::abs(p[1] - q[1]) + std::abs(p[2] - q[2])) / (3 * 255.0f);
        }
    if (E == 0) return 0;
    std::vector<float> jumps(w, w + E);
    std::nth_element(jumps.begin(), jumps.begin() + (E - 1) / 2, jumps.end());
    const float median = std::max(jumps[(E - 1) / 2], 1e-3f);
    for (int e = 0; e < E; e++) w[e] = std::max(std::exp(-w[e] / median), 0.1f);
    return E;
}

// Region of every pixel: map (H, W), -1 = none. Without regions (region = null): the closest corner of its triangle.
// triangle (H, W): number of its triangle, not written if null.
API void region_map(const float* src, const int32_t* tris, const int32_t* region, int32_t T, int32_t H, int32_t W,
                    int32_t* map, int32_t* triangle) {
    std::fill(map, map + (size_t)H * W, -1);
    if (triangle) std::fill(triangle, triangle + (size_t)H * W, -1);
    for (int t = 0; t < T; t++) {
        const float* p[3] = {src + 2 * tris[3 * t], src + 2 * tris[3 * t + 1], src + 2 * tris[3 * t + 2]};
        std::sort(p, p + 3, [](const float* a, const float* b) { return a[1] < b[1]; });
        const int first = std::max(ceil_int(p[0][1]), 0), last = std::min(floor_int(p[2][1]), H - 1);
        for (int y = first; y <= last; y++) {
            const auto cross = [&](const float* a, const float* b) {  // x of the line a b in this row
                return b[1] > a[1] ? a[0] + (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) : a[0];
            };
            const float u = cross(p[0], p[2]);  // the longest side, and one of the others
            const float v = y < p[1][1] || p[1][1] == p[2][1] ? cross(p[0], p[1]) : cross(p[1], p[2]);
            const int x0 = std::max(ceil_int(std::min(u, v) - 1e-3f), 0);
            const int x1 = std::min(floor_int(std::max(u, v) + 1e-3f), W - 1);
            if (triangle && x0 <= x1) std::fill(triangle + (size_t)y * W + x0, triangle + (size_t)y * W + x1 + 1, t);
            if (region) {
                if (x0 <= x1) std::fill(map + (size_t)y * W + x0, map + (size_t)y * W + x1 + 1, region[t]);
                continue;
            }
            float px[3], dy[3];
            int32_t number[3];
            for (int k = 0; k < 3; k++) {
                px[k] = p[k][0];
                dy[k] = (y - p[k][1]) * (y - p[k][1]);
                number[k] = (int32_t)((p[k] - src) / 2);
            }
            int32_t* row = map + (size_t)y * W;
            for (int x = x0; x <= x1; x++) {
                const float a = (x - px[0]) * (x - px[0]) + dy[0], b = (x - px[1]) * (x - px[1]) + dy[1];
                const float c = (x - px[2]) * (x - px[2]) + dy[2], ab = b < a ? b : a;
                const int32_t closest = b < a ? number[1] : number[0];
                row[x] = c < ab ? number[2] : closest;
            }
        }
    }
}

// Compare the disparities of two meshes, and correct the regions of the first one that disagree.
// map, other_map (H, W): from region_map; disp (R,), other_disp: of the regions. Each image is matched with x - d, the
// other one is mirrored: pixel x of the first image <-> W - 1 - (x - d) of the other one.
// A region disagrees if less than half of its pixels have a disparity within ``tolerance`` on the other side; it is
// kept if most of it falls outside the other image. It is occluded or wrong, and gets the smallest disparity (the
// background) among its neighbours that agree, then among those corrected so far, and so on. Edges (E, 2): neighbours.
// Thin objects disagree as well, but the images contradict the background there: a region is left as it is if its cost
// U (R, D) would rise by ``margin`` or more.
// out (R,): corrected disparities; agrees (R,): 1 = the region agreed.
API void correct_regions(const int32_t* map, const float* disp, int32_t R, const int32_t* other_map,
                         const float* other_disp, int32_t H, int32_t W, const int32_t* edges, int32_t E, const float* U,
                         int32_t D, float tolerance, float margin, float* out, uint8_t* agrees) {
    std::vector<int> pixels(R, 0), agree(R, 0), outside(R, 0), shift(R);
    for (int r = 0; r < R; r++) shift[r] = (int)std::nearbyint(disp[r]);
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            const int r = map[(size_t)y * W + x];
            if (r < 0) continue;
            pixels[r]++;
            if (x < shift[r]) {
                outside[r]++;
                continue;
            }
            const int s = other_map[(size_t)y * W + W - 1 - (x - shift[r])];
            if (s >= 0) agree[r] += std::fabs(other_disp[s] - disp[r]) <= tolerance;
        }
    std::vector<char> ok(R);
    for (int r = 0; r < R; r++) ok[r] = 2 * agree[r] >= pixels[r] || 2 * outside[r] > pixels[r];
    std::copy(ok.begin(), ok.end(), agrees);

    const float none = 1e30f;
    std::copy(disp, disp + R, out);
    std::vector<float> lowest(R);
    for (bool changed = true; changed;) {
        std::fill(lowest.begin(), lowest.end(), none);
        for (int e = 0; e < E; e++) {
            const int a = edges[2 * e], b = edges[2 * e + 1];
            if (ok[a] && !ok[b]) lowest[b] = std::min(lowest[b], out[a]);
            if (ok[b] && !ok[a]) lowest[a] = std::min(lowest[a], out[b]);
        }
        changed = false;
        for (int r = 0; r < R; r++)
            if (lowest[r] < none) {
                out[r] = lowest[r];
                ok[r] = changed = true;
            }
    }
    const auto cost = [&](int r, float d) { return U[(size_t)r * D + std::clamp((int)std::nearbyint(d), 0, D - 1)]; };
    for (int r = 0; r < R; r++)
        if (cost(r, out[r]) >= cost(r, disp[r]) + margin) out[r] = disp[r];
}

// Move the points on image edges to the closer side. Such a point is shared by the object and the background but has
// only one disparity: with that of the object, the object keeps its shape and the background is stretched.
// contour (V,): 1 = on an image edge; edges (E, 2): neighbours; disp (V,), changed in place. A point takes the largest
// disparity among its neighbours that exceeds its own by more than ``jump`` and at which its cost U (V, D) is less than
// ``margin`` higher: many edges are just texture of the background, and must not follow an object next to them.
// Repeated ``passes`` times, along the edges.
API void raise_contours(const uint8_t* contour, const int32_t* edges, int32_t E, const float* U, int32_t V, int32_t D,
                        float jump, float margin, int32_t passes, float* disp) {
    const auto cost = [&](int v, float d) { return U[(size_t)v * D + std::clamp((int)std::nearbyint(d), 0, D - 1)]; };
    const std::vector<float> first(disp, disp + V);
    std::vector<float> before;
    for (int pass = 0; pass < passes; pass++) {
        before.assign(disp, disp + V);
        const auto offer = [&](int v, float d) {
            if (!contour[v] || d <= disp[v] || d <= first[v] + jump) return;
            if (cost(v, d) < cost(v, first[v]) + margin) disp[v] = d;
        };
        for (int e = 0; e < E; e++) {
            offer(edges[2 * e], before[edges[2 * e + 1]]);
            offer(edges[2 * e + 1], before[edges[2 * e]]);
        }
    }
}

// Put points on image edges where their neighbours say they belong: on the plane d = a + b * x + c * y through the
// neighbours on the same side of the depth edge. A plane in space is such a plane in disparity, so the points keep
// their position relative to each other in every view.
// src (V, 2); lines (K, 2): segments along the image edges, only their points are changed; edges (E, 2): of the mesh;
// agrees (V,): from correct_regions; U (V, D): costs; disp (V,), changed in place.
// Side: the points up to ``hops`` segments away along the lines are split into groups wherever their sorted disparities
// are more than ``gap`` apart, and the largest group wins (a tie: the one the point belongs to, else the closer one).
// Plane: fitted to this group and to the neighbours in the mesh within ``gap`` of it; the weights fall with the
// distance.
// A point moves to the plane
// - if it is more than ``gap`` behind it, i.e. it stands out from the contour of an object, and its cost rises by less
//   than ``margin``: the image must not contradict it
// - if it is on the same side, but the other image contradicts its disparity
// All points move at the same time, ``passes`` times.
API void fit_contours(const float* src, int32_t V, const int32_t* lines, int32_t K, const int32_t* edges, int32_t E,
                      const uint8_t* agrees, const float* U, int32_t D, int32_t hops, float gap, float margin,
                      int32_t passes, float* disp) {
    const auto cost = [&](int v, float d) { return U[(size_t)v * D + std::clamp((int)std::nearbyint(d), 0, D - 1)]; };
    const Neighbours along(lines, K, V), around(edges, E, V);
    std::vector<int> points, line, start(1, 0);  // line[start[i]..start[i + 1]]: up to ``hops`` segments from points[i]
    for (int v = 0; v < V; v++) {
        if (along.begin(v) == along.end(v)) continue;
        const size_t own = line.size();
        line.push_back(v);
        for (size_t h = 0, first = own; h < (size_t)hops; h++) {
            const size_t end = line.size();
            for (size_t i = first; i < end; i++)
                for (const int *n = along.begin(line[i]), *last = along.end(line[i]); n < last; n++)
                    if (std::find(line.begin() + own, line.end(), *n) == line.end()) line.push_back(*n);
            first = end;
        }
        line[own] = line.back();  // without the point itself
        line.pop_back();
        points.push_back(v);
        start.push_back((int)line.size());
    }

    const std::vector<float> matched(disp, disp + V);
    std::vector<float> before, sorted;
    std::vector<int> used;
    std::vector<char> changed(V, 1), now(V, 0);  // in the last pass, in this pass
    for (int pass = 0; pass < passes; pass++) {
        before.assign(disp, disp + V);
        std::fill(now.begin(), now.end(), 0);
        const auto is_changed = [&](int n) { return changed[n] != 0; };
        for (size_t i = 0; i < points.size(); i++) {
            const int v = points[i], *first = line.data() + start[i], *last = line.data() + start[i + 1];
            if (!changed[v] && std::none_of(first, last, is_changed) &&
                std::none_of(around.begin(v), around.end(v), is_changed))
                continue;
            const auto set = [&](float d) {
                disp[v] = d;
                now[v] = d != before[v];
            };
            sorted.clear();
            for (const int* n = first; n < last; n++) sorted.push_back(before[*n]);
            std::sort(sorted.begin(), sorted.end());
            float low = 0, high = 0;
            size_t most = 0;
            bool mine = false;
            for (size_t j = 0, k; j < sorted.size(); j = k) {
                for (k = j + 1; k < sorted.size() && sorted[k] - sorted[k - 1] <= gap;) k++;
                const bool own = before[v] >= sorted[j] - gap && before[v] <= sorted[k - 1] + gap;
                if (k - j < most || (k - j == most && mine && !own)) continue;
                low = sorted[j];
                high = sorted[k - 1];
                most = k - j;
                mine = own;
            }
            if (agrees[v] && high <= matched[v]) {  // the plane is at most at high + gap: not far enough in front
                set(matched[v]);
                continue;
            }
            used.clear();
            for (const int* n = first; n < last; n++)
                if (before[*n] >= low && before[*n] <= high) used.push_back(*n);
            for (const int* n = around.begin(v); n < around.end(v); n++)
                if (before[*n] >= low - gap && before[*n] <= high + gap &&
                    std::find(used.begin(), used.end(), *n) == used.end())
                    used.push_back(*n);
            if (used.size() < 2) continue;

            const float d = std::clamp(plane_at(src, v, used, before.data()), std::max(low - gap, 0.0f), high + gap);
            const bool same_side = std::fabs(d - matched[v]) <= gap;
            const bool move = same_side ? !agrees[v] : d > matched[v] && cost(v, d) < cost(v, matched[v]) + margin;
            set(move ? d : matched[v]);
        }
        changed.swap(now);
    }
}

// Join the regions into a mesh, torn where they disagree: around every vertex, the disparities of its regions are
// sorted and split wherever the gap exceeds ``weld``. Every group gets its own copy of the vertex, at its mean
// disparity.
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

    *n_gaps = add_gaps(seams, S, out_tris, gaps);
    return G;
}

// Give every side of a line its own copy of the points on it, before they are matched.
// tris (T, 3), V: number of points; lines (K, 2): mesh edges along the image edges. A point with only one side, like the
// end of a line, stays as it is. out_tris (T, 3): the new points; origin (<= 3 * T,): the point each of them is a copy of.
// seams (<= 3 * T / 2, 4): all inner edges, see find_seams; n_seams: their number. Returns the number of new points.
API int32_t split_points(const int32_t* tris, int32_t T, int32_t V, const int32_t* lines, int32_t K, int32_t* out_tris,
                         int32_t* origin, int32_t* seams, int32_t* n_seams) {
    const Neighbours along(lines, K, V);
    const auto is_line = [&](int u, int v) { return std::find(along.begin(u), along.end(u), v) != along.end(u); };
    std::vector<int32_t> number(T);
    std::iota(number.begin(), number.end(), 0);
    *n_seams = find_seams(tris, number.data(), T, V, seams);
    const std::vector<int> side = find_sides(tris, T, seams, *n_seams, is_line);
    std::vector<int> of_point(V, -1), of_side(3 * (size_t)T, -1);
    int n = 0;
    for (int c = 0; c < 3 * T; c++) {
        const int v = tris[c];
        int& k = along.begin(v) == along.end(v) ? of_point[v] : of_side[side[c]];
        if (k < 0) {
            k = n;
            origin[n++] = v;
        }
        out_tris[c] = k;
    }
    return n;
}

// Join the copies of split_points again where they agree: the disparities at a point are sorted and split wherever the
// gap exceeds ``weld``, and every group becomes one vertex at its mean disparity.
// src (V, 2): the points before they were split; split (T, 3), origin (N,), seams (S, 4): from split_points; disp (N,).
// Output: out_src (<= N, 2), out_d, out_tris (T, 3), gaps (<= 3 * T + 2, 3): see weld; front (V,): the closest vertex at
// every point, -1 = none. Returns the number of vertices.
API int32_t join_points(const float* src, int32_t V, const int32_t* split, int32_t T, const int32_t* origin, int32_t N,
                        const int32_t* seams, int32_t S, const float* disp, float weld, float* out_src, float* out_d,
                        int32_t* out_tris, int32_t* gaps, int32_t* n_gaps, int32_t* front) {
    std::vector<int> order(N), vertex(N), count;
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        if (origin[a] != origin[b]) return origin[a] < origin[b];
        return disp[a] != disp[b] ? disp[a] < disp[b] : a < b;
    });
    std::fill(front, front + V, -1);
    int G = 0;
    for (int i = 0; i < N; i++) {
        const int k = order[i], v = origin[k];
        if (i == 0 || origin[order[i - 1]] != v || disp[k] - disp[order[i - 1]] > weld) {
            out_src[2 * G] = src[2 * v];
            out_src[2 * G + 1] = src[2 * v + 1];
            out_d[G++] = 0;
            count.push_back(0);
        }
        out_d[G - 1] += disp[k];
        count[G - 1]++;
        vertex[k] = front[v] = G - 1;
    }
    for (int g = 0; g < G; g++) out_d[g] /= count[g];
    for (int c = 0; c < 3 * T; c++) out_tris[c] = vertex[split[c]];
    *n_gaps = add_gaps(seams, S, out_tris, gaps);
    return G;
}

// Tear the mesh of the points along image edges with a depth jump.
// src (V, 2), tris (T, 3), disp (V,); lines (K, 2): mesh edges along the image edges, the only ones that can be torn.
// The lines through a point divide the triangles around it into sides. The disparity of a side at the point is
// extrapolated from the points beyond the line (up to ``rings`` triangles away, without the line itself, the largest
// group without a step of more than ``gap``): on a slanted surface it is the one of the point, so only the depth jump
// counts, not the slope. The points hold the disparity of the object. A side that is ``high`` or more behind it gets
// its own copy of the point, at the extrapolated disparity. So does one that is connected to such a side along the line
// and ``low`` or more behind; if there are no points beyond the line, it takes the disparity of two torn sides next to it.
// Output: out_src (<= V + 3 * T, 2), out_d, out_tris (T, 3), gaps (<= 3 * T + 2, 3): see weld; the first V vertices are
// the points. Returns the number of vertices.
API int32_t tear(const float* src, int32_t V, const int32_t* tris, int32_t T, const float* disp, const int32_t* lines,
                 int32_t K, float high, float low, float gap, int32_t rings, float* out_src, float* out_d,
                 int32_t* out_tris, int32_t* gaps, int32_t* n_gaps) {
    std::copy(src, src + 2 * (size_t)V, out_src);
    std::copy(disp, disp + V, out_d);
    std::copy(tris, tris + 3 * (size_t)T, out_tris);
    const Neighbours along(lines, K, V);
    const auto is_line = [&](int u, int v) { return std::find(along.begin(u), along.end(u), v) != along.end(u); };

    // all inner edges; the corners of a side are joined across those that are not lines
    std::vector<int32_t> number(T), seams(4 * (3 * (size_t)T / 2 + 1));
    std::iota(number.begin(), number.end(), 0);
    const int S = find_seams(tris, number.data(), T, V, seams.data());
    const std::vector<int> side = find_sides(tris, T, seams.data(), S, is_line);
    std::vector<int> pairs, torn_edges;
    for (int i = 0; i < S; i++) {
        const int32_t* s = seams.data() + 4 * (size_t)i;
        if (is_line(tris[s[0]], tris[s[1]])) {
            torn_edges.push_back(i);
            continue;
        }
        pairs.push_back(s[0] / 3);
        pairs.push_back(s[2] / 3);
    }
    const Neighbours next(pairs.data(), (int)pairs.size() / 2, T);  // triangles, not across the lines

    // number the sides of the points on lines
    std::vector<int> id(3 * (size_t)T, -1), point, count(V, 0), corner_side(3 * (size_t)T, -1);
    for (int c = 0; c < 3 * T; c++) {
        if (along.begin(tris[c]) == along.end(tris[c])) continue;
        int& k = id[side[c]];
        if (k < 0) {
            k = (int)point.size();
            point.push_back(tris[c]);
            count[tris[c]]++;
        }
        corner_side[c] = k;
    }
    const int N = (int)point.size();
    std::vector<int> first(N + 1, 0), members;  // their triangles
    for (const int k : corner_side)
        if (k >= 0) first[k + 1]++;
    for (int k = 0; k < N; k++) first[k + 1] += first[k];
    members.resize(first[N]);
    std::vector<int> pos(first.begin(), first.end() - 1);
    for (int c = 0; c < 3 * T; c++)
        if (corner_side[c] >= 0) members[pos[corner_side[c]]++] = c / 3;

    const float none = -1;
    std::vector<float> value(N, none);
    std::vector<int> seen_tri(T, -1), seen(V, -1), queue, used, own;
    for (int k = 0; k < N; k++) {
        const int v = point[k];
        if (count[v] < 2) continue;
        seen[v] = k;  // leave out the line itself: three segments in both directions
        own.assign(1, v);
        for (size_t h = 0, from = 0; h < 3; h++) {
            const size_t end = own.size();
            for (size_t i = from; i < end; i++)
                for (const int* n = along.begin(own[i]); n < along.end(own[i]); n++)
                    if (seen[*n] != k) {
                        seen[*n] = k;
                        own.push_back(*n);
                    }
            from = end;
        }
        queue.assign(members.begin() + first[k], members.begin() + first[k + 1]);
        for (const int t : queue) seen_tri[t] = k;
        used.clear();
        for (size_t h = 0, from = 0; h <= (size_t)rings; h++) {
            const size_t end = queue.size();
            for (size_t i = from; i < end; i++) {
                for (int j = 0; j < 3; j++) {
                    const int n = tris[3 * queue[i] + j];
                    if (seen[n] != k) {
                        seen[n] = k;
                        used.push_back(n);
                    }
                }
                if (h < (size_t)rings)
                    for (const int* n = next.begin(queue[i]); n < next.end(queue[i]); n++)
                        if (seen_tri[*n] != k) {
                            seen_tri[*n] = k;
                            queue.push_back(*n);
                        }
            }
            from = end;
        }
        if (used.empty()) continue;
        // the largest group of similar disparities, close points count more
        std::sort(used.begin(), used.end(),
                  [&](int a, int b) { return disp[a] != disp[b] ? disp[a] < disp[b] : a < b; });
        size_t best = 0, best_end = 0;
        double most = 0;
        for (size_t i = 0, j; i < used.size(); i = j) {
            double w = 0;
            for (j = i; j < used.size() && (j == i || disp[used[j]] - disp[used[j - 1]] <= gap); j++)
                w += 1 / (std::hypot(src[2 * used[j]] - src[2 * v], src[2 * used[j] + 1] - src[2 * v + 1]) + 1);
            if (w > most) {
                most = w;
                best = i;
                best_end = j;
            }
        }
        used.erase(used.begin() + best_end, used.end());
        used.erase(used.begin(), used.begin() + best);
        value[k] = std::clamp(plane_at(src, v, used, disp), std::max(disp[used.front()] - gap, 0.0f),
                              disp[used.back()] + gap);
    }

    // sides that continue each other along a line
    pairs.clear();
    for (const int i : torn_edges)
        for (int j = 0; j < 4; j += 2) {
            pairs.push_back(corner_side[seams[4 * (size_t)i + j]]);
            pairs.push_back(corner_side[seams[4 * (size_t)i + j + 1]]);
        }
    const Neighbours beside(pairs.data(), (int)pairs.size() / 2, N);
    std::vector<char> torn(N, 0);
    queue.clear();
    for (int k = 0; k < N; k++)
        if (value[k] != none && disp[point[k]] - value[k] >= high) {
            torn[k] = 1;
            queue.push_back(k);
        }
    for (size_t i = 0; i < queue.size(); i++)
        for (const int* n = beside.begin(queue[i]); n < beside.end(queue[i]); n++) {
            if (torn[*n] || count[point[*n]] < 2) continue;
            if (value[*n] == none) {
                float sum = 0;
                int number_torn = 0;
                for (const int* m = beside.begin(*n); m < beside.end(*n); m++)
                    if (torn[*m]) {
                        sum += value[*m];
                        number_torn++;
                    }
                if (number_torn < 2 || disp[point[*n]] - sum / number_torn < low) continue;
                value[*n] = sum / number_torn;
            } else if (disp[point[*n]] - value[*n] < low) {
                continue;
            }
            torn[*n] = 1;
            queue.push_back(*n);
        }

    std::vector<int> kept(V, 0), copy(N, -1);  // kept: sides that stay with the object
    for (int k = 0; k < N; k++) kept[point[k]] += !torn[k];
    int G = V;
    for (int k = 0; k < N; k++) {
        const int v = point[k];
        if (!torn[k] || !kept[v]) continue;  // nothing would be left of the object
        out_src[2 * G] = src[2 * v];
        out_src[2 * G + 1] = src[2 * v + 1];
        out_d[G] = value[k];
        copy[k] = G++;
    }
    for (int c = 0; c < 3 * T; c++)
        if (corner_side[c] >= 0 && copy[corner_side[c]] >= 0) out_tris[c] = copy[corner_side[c]];
    *n_gaps = add_gaps(seams.data(), S, out_tris, gaps);
    return G;
}
