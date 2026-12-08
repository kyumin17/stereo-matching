// Steps 2, 3 and 5 of canny_mesh.py: image edges -> points and constraint segments, triangles -> regions.
// Plain C interface for ctypes; canny_mesh.py compiles this file on first use.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <queue>
#include <utility>
#include <vector>

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif

namespace {

using std::vector;

// The 8 neighbours: first the direct ones, then the diagonal ones. OPP[k] = the way back.
const int DX[8] = {1, 0, -1, 0, 1, -1, -1, 1};
const int DY[8] = {0, 1, 0, -1, 1, 1, -1, -1};
const int OPP[8] = {2, 3, 0, 1, 6, 7, 4, 5};

int degree(uint8_t links) { return __builtin_popcount(links); }

// Edge pixels are linked to a graph, cut into chains at its junctions and end points, and simplified.
// Pixels are addressed as q = (y + 1) * P + x + 1: one pixel of padding, so neighbours need no bounds check.
struct Builder {
    int H, W, P;
    double simplify, max_edge;
    int min_len;
    double* V;   // (x, y) per point
    int32_t* S;  // two points per segment
    int nv = 0, ns = 0;
    vector<uint8_t> edge, link, left, mark;  // mark: pixels on a segment
    vector<int32_t> id;                      // point at a pixel, -1 = none
    vector<int> edge_pixels, chain, cx, cy;
    vector<char> keep;
    vector<std::pair<int, int>> todo;

    int point(int q) {
        if (id[q] < 0) {
            V[2 * nv] = q % P - 1;
            V[2 * nv + 1] = q / P - 1;
            id[q] = nv++;
        }
        return id[q];
    }

    void segment(int a, int b) {
        S[2 * ns] = a;
        S[2 * ns + 1] = b;
        ns++;
    }

    void read_edges(const uint8_t* image) {
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W;) {
                uint64_t block;
                if (x + 8 <= W) {  // most of the image is empty
                    std::memcpy(&block, image + (size_t)y * W + x, 8);
                    if (!block) {
                        x += 8;
                        continue;
                    }
                }
                for (int end = std::min(x + 8, W); x < end; x++)
                    if (image[(size_t)y * W + x]) {
                        int q = (y + 1) * P + x + 1;
                        edge[q] = 1;
                        edge_pixels.push_back(q);
                    }
            }
        // diagonal links only where there is no way round over a direct neighbour: no two links cross
        for (int q : edge_pixels) {
            uint8_t m = 0;
            for (int k = 0; k < 8; k++)
                if (edge[q + DY[k] * P + DX[k]] && (k < 4 || (!edge[q + DX[k]] && !edge[q + DY[k] * P]))) m |= 1 << k;
            link[q] = m;
        }
        left = link;
    }

    // Douglas-Peucker on chain[a..b], sets keep[]
    void douglas_peucker(int a, int b) {
        todo.assign(1, {a, b});
        while (!todo.empty()) {
            auto [i, j] = todo.back();
            todo.pop_back();
            double dx = cx[j] - cx[i], dy = cy[j] - cy[i], len2 = dx * dx + dy * dy, worst = simplify * simplify;
            int k = -1;
            for (int m = i + 1; m < j; m++) {
                double px = cx[m] - cx[i], py = cy[m] - cy[i];
                double t = len2 > 0 ? std::clamp((px * dx + py * dy) / len2, 0.0, 1.0) : 0.0;
                double ex = px - t * dx, ey = py - t * dy, d2 = ex * ex + ey * ey;
                if (d2 > worst) worst = d2, k = m;
            }
            if (k < 0) continue;
            keep[k] = 1;
            todo.push_back({i, k});
            todo.push_back({k, j});
        }
    }

    // Follow the links from pixel q in direction k up to the next junction or end point, and add the segments.
    void trace(int q, int k) {
        const int start = q;
        chain.assign(1, q);
        while (true) {
            left[q] &= ~(1 << k);
            q += DY[k] * P + DX[k];
            left[q] &= ~(1 << OPP[k]);
            chain.push_back(q);
            if (degree(link[q]) != 2 || q == start || !left[q]) break;
            k = __builtin_ctz(left[q]);
        }
        const int m = (int)chain.size();
        const bool loop = chain[0] == chain[m - 1];
        const bool loose = loop || degree(link[chain[0]]) == 1 || degree(link[chain[m - 1]]) == 1;
        if ((loose && m < min_len) || (loop && m < 5)) return;

        cx.resize(m);
        cy.resize(m);
        for (int i = 0; i < m; i++) cx[i] = chain[i] % P, cy[i] = chain[i] / P;
        keep.assign(m, 0);
        keep[0] = keep[m - 1] = 1;
        if (loop) {
            keep[m / 2] = 1;
            douglas_peucker(0, m / 2);
            douglas_peucker(m / 2, m - 1);
        } else {
            douglas_peucker(0, m - 1);
        }
        int from = 0, pa = chain[0];
        for (int to = 1; to < m; to++) {
            if (!keep[to]) continue;
            int parts = (int)std::ceil(std::hypot(cx[to] - cx[from], cy[to] - cy[from]) / max_edge);
            for (int r = 1; r <= parts; r++) {
                int pb = chain[from + (int)std::lround(double(to - from) * r / parts)];
                if (pa != pb) {
                    const int a = point(pa), b = point(pb);  // not inside the call: its order is up to the compiler
                    segment(a, b);
                    draw(pa, pb);
                }
                pa = pb;
            }
            from = to;
        }
    }

    void draw(int pa, int pb) {
        const int xa = pa % P, ya = pa / P, xb = pb % P, yb = pb / P;
        for (int f = 0; f <= 8; f++)
            mark[(int)std::lround(ya + (yb - ya) * f / 8.0) * P + (int)std::lround(xa + (xb - xa) * f / 8.0)] = 1;
    }

    // Hexagonal grid in the empty parts, at least 0.6 * spacing away from every segment
    void free_points(double spacing) {
        const double h = spacing * std::sqrt(3.0) / 2, radius = 0.6 * spacing;
        int row = 0;
        for (double y = h; y < H - 1 - h / 2; y += h, row++)
            for (double x = spacing * (row % 2 ? 1.0 : 0.5); x < W - 1 - 0.3 * spacing; x += spacing) {
                const int xi = (int)std::lround(x) + 1, yi = (int)std::lround(y) + 1;
                bool empty = true;
                for (int dy = -(int)radius; dy <= (int)radius && empty; dy++) {
                    if (yi + dy < 1 || yi + dy > H) continue;
                    const int w = (int)std::sqrt(radius * radius - dy * dy);
                    const int a = std::max(xi - w, 1), b = std::min(xi + w, W);
                    empty = !std::memchr(&mark[(yi + dy) * P + a], 1, b - a + 1);
                }
                if (empty) {
                    V[2 * nv] = x;
                    V[2 * nv + 1] = y;
                    nv++;
                }
            }
    }

    void image_border(double spacing) {
        const int nx = std::max(1, (int)std::lround(W / spacing)), ny = std::max(1, (int)std::lround(H / spacing));
        auto at = [&](int x, int y) { return point((y + 1) * P + x + 1); };
        auto px = [&](int i) { return (int)std::lround(double(W - 1) * i / nx); };
        auto py = [&](int i) { return (int)std::lround(double(H - 1) * i / ny); };
        vector<int> ring;
        for (int i = 0; i < nx; i++) ring.push_back(at(px(i), 0));
        for (int i = 0; i < ny; i++) ring.push_back(at(W - 1, py(i)));
        for (int i = nx; i > 0; i--) ring.push_back(at(px(i), H - 1));
        for (int i = ny; i > 0; i--) ring.push_back(at(0, py(i)));
        for (size_t i = 0; i < ring.size(); i++) segment(ring[i], ring[(i + 1) % ring.size()]);
    }
};

}  // namespace

// Points and constraint segments of an edge map (H, W; 0 = no edge). V and S must have room for 2 * (edge pixels) +
// 2 * H * W / spacing^2 + 4 * (H + W) / spacing + 64 rows. Returns the number of points; n_segments: of segments.
API int32_t mesh_points(const uint8_t* image, int32_t H, int32_t W, double simplify, double max_edge, int32_t min_len,
                        double spacing, double* V, int32_t* S, int32_t* n_segments) {
    Builder b{H, W, W + 2, simplify, max_edge, min_len, V, S};
    const size_t n = (size_t)b.P * (H + 2);
    b.edge.assign(n, 0);
    b.link.assign(n, 0);
    b.mark.assign(n, 0);
    b.id.assign(n, -1);
    b.read_edges(image);
    for (int loops = 0; loops < 2; loops++)  // closed loops without a junction are what the first pass leaves
        for (int q : b.edge_pixels)
            if (loops || degree(b.link[q]) != 2)
                while (b.left[q]) b.trace(q, __builtin_ctz(b.left[q]));
    b.free_points(spacing);
    b.image_border(spacing);
    *n_segments = b.ns;
    return b.nv;
}

// Group the triangles T (M, 3) into regions of about ``area`` px that do not cross the constraint segments S (K, 2).
// One seed triangle per grid cell; every triangle goes to the seed with the shortest path (distance * colour change).
// B (M, 3): the triangle opposite of each corner, -1 = none. image: (H, W, 3).
// Writes region (M,), returns the number of regions.
API int32_t group_triangles(const double* V, int32_t N, const int32_t* T, const int32_t* B, int32_t M, const int32_t* S,
                            int32_t K, const uint8_t* image, int32_t H, int32_t W, double area, int32_t* region) {
    // segments by their smaller end point
    vector<int32_t> first(N + 1, 0), other(K);
    for (int i = 0; i < K; i++) first[std::min(S[2 * i], S[2 * i + 1]) + 1]++;
    for (int i = 0; i < N; i++) first[i + 1] += first[i];
    vector<int32_t> pos(first.begin(), first.end() - 1);
    for (int i = 0; i < K; i++) other[pos[std::min(S[2 * i], S[2 * i + 1])]++] = std::max(S[2 * i], S[2 * i + 1]);
    auto constrained = [&](int a, int b) {
        if (a > b) std::swap(a, b);
        return std::find(other.begin() + first[a], other.begin() + first[a + 1], b) != other.begin() + first[a + 1];
    };

    struct Tri {
        float x, y, area, colour[3];
    };
    vector<Tri> tri(M);
    vector<int32_t> next(3 * (size_t)M);  // neighbours that are not behind a constraint
    for (int i = 0; i < M; i++) {
        const double *a = V + 2 * T[3 * i], *b = V + 2 * T[3 * i + 1], *c = V + 2 * T[3 * i + 2];
        Tri& t = tri[i];
        t.x = (float)((a[0] + b[0] + c[0]) / 3);
        t.y = (float)((a[1] + b[1] + c[1]) / 3);
        t.area = (float)(std::fabs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) / 2);
        const int x = std::clamp((int)std::lround(t.x), 1, W - 2), y = std::clamp((int)std::lround(t.y), 1, H - 2);
        for (int k = 0; k < 3; k++) {
            int sum = 0;
            for (int dy = -1; dy <= 1; dy++)
                for (int dx = -1; dx <= 1; dx++) sum += image[((size_t)(y + dy) * W + x + dx) * 3 + k];
            t.colour[k] = sum / 9.0f;
            const int o = B[3 * i + k];
            next[3 * i + k] = o < 0 || constrained(T[3 * i + (k + 1) % 3], T[3 * i + (k + 2) % 3]) ? -1 : o;
        }
    }

    using Item = std::pair<float, int32_t>;
    std::priority_queue<Item, vector<Item>, std::greater<Item>> queue;
    vector<float> dist(M, 1e30f);
    std::fill(region, region + M, -1);
    int32_t R = 0;
    auto seed = [&](int i) {
        dist[i] = 0;
        region[i] = R++;
        queue.push({0.0f, i});
    };
    auto grow = [&] {
        while (!queue.empty()) {
            auto [d, i] = queue.top();
            queue.pop();
            if (d > dist[i]) continue;
            for (int k = 0; k < 3; k++) {
                const int o = next[3 * i + k];
                if (o < 0) continue;
                const Tri &a = tri[i], &b = tri[o];
                const float jump = std::fabs(a.colour[0] - b.colour[0]) + std::fabs(a.colour[1] - b.colour[1]) +
                                   std::fabs(a.colour[2] - b.colour[2]);
                const float e = d + std::hypot(a.x - b.x, a.y - b.y) * (1 + jump / 15) + 1e-3f;
                if (e < dist[o]) {
                    dist[o] = e;
                    region[o] = region[i];
                    queue.push({e, o});
                }
            }
        }
    };
    // seeds: the largest triangle of every grid cell, then one for every closed piece that has none
    const double cell = std::sqrt(area);
    const int gw = (int)(W / cell) + 1, gh = (int)(H / cell) + 1;
    vector<int32_t> largest((size_t)gw * gh, -1);
    for (int i = 0; i < M; i++) {
        int32_t& s = largest[(size_t)(tri[i].y / cell) * gw + (size_t)(tri[i].x / cell)];
        if (s < 0 || tri[i].area > tri[s].area) s = i;
    }
    for (int s : largest)
        if (s >= 0) seed(s);
    grow();
    for (int i = 0; i < M; i++)
        if (region[i] < 0) {
            seed(i);
            grow();
        }
    return R;
}
