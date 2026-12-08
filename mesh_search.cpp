// Matching costs of the regions (boxes around their triangles are shifted along the rows and compared with the other
// image) and belief propagation between them.
// Plain C interface for ctypes; mesh_search.py compiles this file on first use.

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <thread>
#include <utility>
#include <vector>

#if defined(__x86_64__)
#include <immintrin.h>
#endif

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif

namespace {

const int BITS = 24;  // 5 x 5 census without the centre

// f(thread, first row, end row) on every thread
void parallel_rows(int H, int threads, const std::function<void(int, int, int)>& f) {
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; t++)
        pool.emplace_back(f, t, (int)((int64_t)H * t / threads), (int)((int64_t)H * (t + 1) / threads));
    for (auto& t : pool) t.join();
}

#if defined(__x86_64__)
__attribute__((target("avx2"))) int add_differences_avx2(const uint32_t* a, const uint32_t* b, int n, int32_t* sum) {
    const __m256i bits = _mm256_setr_epi8(0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,  //
                                          0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4);
    const __m256i low = _mm256_set1_epi8(15), one8 = _mm256_set1_epi8(1), one16 = _mm256_set1_epi16(1);
    int x = 0;
    for (; x + 8 <= n; x += 8) {
        const __m256i v = _mm256_xor_si256(_mm256_loadu_si256((const __m256i*)(a + x)),
                                           _mm256_loadu_si256((const __m256i*)(b + x)));
        const __m256i count = _mm256_add_epi8(  // bits set in each byte
            _mm256_shuffle_epi8(bits, _mm256_and_si256(v, low)),
            _mm256_shuffle_epi8(bits, _mm256_and_si256(_mm256_srli_epi16(v, 4), low)));
        const __m256i diff = _mm256_madd_epi16(_mm256_maddubs_epi16(count, one8), one16);
        _mm256_storeu_si256((__m256i*)(sum + x), _mm256_add_epi32(_mm256_loadu_si256((const __m256i*)(sum + x)), diff));
    }
    return x;
}
#endif

// sum[x] += number of different bits of a[x] and b[x]
void add_differences(const uint32_t* a, const uint32_t* b, int n, int32_t* sum) {
    int x = 0;
#if defined(__x86_64__)
    static const bool avx2 = __builtin_cpu_supports("avx2");
    if (avx2) x = add_differences_avx2(a, b, n, sum);
#endif
    for (; x < n; x++) sum[x] += __builtin_popcount(a[x] ^ b[x]);
}

// Every thread waits until all of them have arrived.
class Barrier {
public:
    explicit Barrier(int n) : n(n), left(n) {}
    void wait() {
        const int now = round.load();
        if (--left == 0) {
            left = n;
            round++;
        } else {
            for (int spin = 0; round.load() == now; spin++)
                if (spin > 1000) std::this_thread::yield();
        }
    }

private:
    const int n;
    std::atomic<int> left, round{0};
};

inline float smaller(float a, float b) { return a < b ? a : b; }

float minimum(const float* v, int n) {
    float lane[8], out = v[0];
    std::fill(lane, lane + 8, v[0]);
    int i = 0;
    for (; i + 8 <= n; i += 8)
        for (int k = 0; k < 8; k++) lane[k] = smaller(lane[k], v[i + k]);
    for (; i < n; i++) out = smaller(out, v[i]);
    for (float x : lane) out = smaller(out, x);
    return out;
}

// Message of a node: out(d') = min_d h(d) + c * min(max(|d - d'| - delta, 0), tau), minus its minimum.
// h (D,) = belief - back (what the receiver sent); buf: 3 * D + 2 * reach values, reach = largest integer < tau.
void message(const float* belief, const float* back, int D, float c, int delta, float tau, int reach, float* buf,
             float* out) {
    const float inf = std::numeric_limits<float>::infinity();
    const int r = std::min(delta, D - 1), pad = r + reach;
    std::fill(buf, buf + pad, inf);
    std::fill(buf + pad + D, buf + 2 * pad + D, inf);
    for (int d = 0; d < D; d++) buf[pad + d] = belief[d] - back[d];
    const float lowest = minimum(buf + pad, D);

    // dead zone: buf[i] = minimum of buf[i .. i + 2 * r], by doubling the width
    const int size = D + 2 * pad, full = 2 * r + 1;
    int width = 1;
    const auto widen = [&](int by) {
        for (int i = 0; i + by < size; i++) buf[i] = smaller(buf[i], buf[i + by]);
        width += by;
    };
    while (2 * width <= full) widen(width);
    if (width < full) widen(full - width);

    // the penalty stops at tau, so that only |d - d'| - delta < tau has to be compared, and the lowest value of all
    const float* g = buf + reach;
    const float most = lowest + c * tau;
    for (int d = 0; d < D; d++) out[d] = smaller(g[d], most) - lowest;
    for (int k = 1; k <= reach; k++) {
        const float add = c * k - lowest;
        for (int d = 0; d < D; d++) out[d] = smaller(out[d], smaller(g[d - k], g[d + k]) + add);
    }
}

struct Box {
    int x0, y0, x1, y1;  // x1, y1 exclusive
    double size() const { return (double)(x1 - x0) * (y1 - y0); }
};

// Pixels in the bounding box of the triangle p (3, 2), enlarged ``scale`` times about its centre; at least one.
Box make_box(const double* p, double scale, int H, int W) {
    int first[2], end[2];
    for (int k = 0; k < 2; k++) {
        const double lo = std::min({p[k], p[2 + k], p[4 + k]}), hi = std::max({p[k], p[2 + k], p[4 + k]});
        const double grow = (hi - lo) / 2 * (scale - 1), mid = std::nearbyint((lo + hi) / 2);
        const int last = (k ? H : W) - 1;
        first[k] = std::clamp((int)std::min(std::ceil(lo - grow), mid), 0, last);
        end[k] = std::clamp((int)std::max(std::floor(hi + grow), mid), 0, last) + 1;
    }
    return {first[0], first[1], end[0], end[1]};
}

}  // namespace

// Census code of every pixel of g (H, W): bit = neighbour brighter than the centre, the border is replicated.
API void census(const float* g, int32_t H, int32_t W, int32_t threads, uint32_t* code) {
    parallel_rows(H, threads, [&](int, int y0, int y1) {
        std::vector<float> pad(5 * (size_t)(W + 4));
        for (int y = y0; y < y1; y++) {
            for (int k = 0; k < 5; k++) {
                const float* row = g + (size_t)std::clamp(y + k - 2, 0, H - 1) * W;
                float* p = &pad[k * (size_t)(W + 4)];
                p[0] = p[1] = row[0];
                std::memcpy(p + 2, row, W * sizeof(float));
                p[W + 2] = p[W + 3] = row[W - 1];
            }
            uint32_t* out = code + (size_t)y * W;
            const float* centre = &pad[2 * (size_t)(W + 4) + 2];
            std::fill(out, out + W, 0u);
            int bit = 0;
            for (int k = 0; k < 25; k++) {
                if (k == 12) continue;
                const float* p = &pad[(k / 5) * (size_t)(W + 4) + k % 5];
                for (int x = 0; x < W; x++) out[x] |= (uint32_t)(p[x] > centre[x]) << bit;
                bit++;
            }
        }
    });
}

// Median cost of all matches ref (x, y) vs other (x - d, y), d = 0..D-1, on a subsample: the cost of a random match.
API float median_cost(const uint32_t* ref, const uint32_t* other, int32_t H, int32_t W, int32_t D, int32_t threads) {
    std::vector<std::array<int64_t, BITS + 1>> hists(threads);
    parallel_rows((H + 7) / 8, threads, [&](int t, int y0, int y1) {
        std::array<int64_t, BITS + 1> hist{};
        for (int y = 8 * y0; y < 8 * y1; y += 8)
            for (int d = 0; d < std::min(D, W); d++)
                for (int x = d; x < W; x += 4)
                    hist[__builtin_popcount(ref[(size_t)y * W + x] ^ other[(size_t)y * W + x - d])]++;
        hists[t] = hist;
    });
    std::array<int64_t, BITS + 1> hist{};
    int64_t total = 0;
    for (const auto& h : hists)
        for (int k = 0; k <= BITS; k++) hist[k] += h[k], total += h[k];
    int k = 0;
    for (int64_t seen = hist[0]; 2 * seen < total; seen += hist[k]) k++;
    return (float)k / BITS;
}

// Cost in [0, 1] of every region for the disparities 0..D-1: U (R, D), the mean of its triangles weighted by area.
// corners (T, 3, 2), area (T,), region (T,): of the triangles. The cost of a triangle is a weighted mean over its
// bounding box enlarged ``scale`` times about the centre: weight 1 in the original box, ``ring`` in the rest.
// Pixels whose match falls outside the other image count as ``outside``.
//
// The sum over a box is the difference of four entries of a summed area table. Only one row of the table is kept: every
// box adds its part when its last row is reached, and subtracts it at the row above its first one.
API void region_costs(const uint32_t* ref, const uint32_t* other, int32_t H, int32_t W, const double* corners,
                      const float* area, const int32_t* region, int32_t T, int32_t R, int32_t D, float scale,
                      float ring, float outside, int32_t threads, float* U) {
    const int out_bits = (int)(outside * BITS + 0.5f);
    std::vector<double> total(R, 0.0);
    for (int t = 0; t < T; t++) total[region[t]] += area[t];

    struct Side {  // top or bottom of a box: cost[region] += w * (table[x1] - table[x0])
        int32_t x0, x1, region;
        float w;
    };
    std::vector<std::pair<int, Side>> sides;  // row of the table, side
    sides.reserve(4 * (size_t)T);
    for (int t = 0; t < T; t++) {
        const double* p = corners + 6 * (size_t)t;
        const Box in = make_box(p, 1.0, H, W), out = make_box(p, scale, H, W);
        const double w = area[t] / total[region[t]] / (BITS * ((1 - ring) * in.size() + ring * out.size()));
        const std::pair<Box, double> boxes[] = {{in, (1 - ring) * w}, {out, ring * w}};
        for (const auto& [b, weight] : boxes) {
            if (b.y0 > 0) sides.push_back({b.y0, {b.x0, b.x1, region[t], (float)-weight}});
            sides.push_back({b.y1, {b.x0, b.x1, region[t], (float)weight}});
        }
    }
    // counting sort by row
    std::vector<int> start(H + 2, 0);
    for (const auto& s : sides) start[s.first + 1]++;
    for (int y = 0; y <= H; y++) start[y + 1] += start[y];
    std::vector<Side> sorted(sides.size());
    std::vector<int> pos(start.begin(), start.end() - 1);
    for (const auto& s : sides) sorted[pos[s.first]++] = s.second;

    std::vector<float> costs((size_t)D * R);
    std::atomic<int> next(0);
    parallel_rows(threads, threads, [&](int, int, int) {
        std::vector<int32_t> column(W), table(W + 1);  // sums of the rows so far: of each column, of all columns < x
        std::vector<double> cost(R);
        for (int d; (d = next++) < D;) {
            const int x0 = std::min(d, W);
            std::fill(column.begin(), column.end(), 0);
            std::fill(cost.begin(), cost.end(), 0.0);
            for (int y = 0; y < H; y++) {
                for (int x = 0; x < x0; x++) column[x] += out_bits;
                add_differences(ref + (size_t)y * W + x0, other + (size_t)y * W, W - x0, column.data() + x0);
                if (start[y + 1] == start[y + 2]) continue;
                for (int x = 0, sum = 0; x < W; x++) table[x + 1] = sum += column[x];
                for (int k = start[y + 1]; k < start[y + 2]; k++) {
                    const Side& s = sorted[k];
                    cost[s.region] += (double)s.w * (table[s.x1] - table[s.x0]);
                }
            }
            std::copy(cost.begin(), cost.end(), costs.begin() + (size_t)d * R);
        }
    });
    const int block = 16;  // transpose
    for (int r0 = 0; r0 < R; r0 += block)
        for (int d = 0; d < D; d++)
            for (int r = r0; r < std::min(r0 + block, R); r++) U[(size_t)r * D + d] = costs[(size_t)d * R + r];
}

// Min-sum loopy belief propagation on a graph of V nodes, see mesh_search.py.
// U (V, D): costs of the nodes; edges (E, 2); c, delta (E,): weight and dead zone. belief (V, D): result.
API void belief_propagation(const float* U, const int32_t* edges, const float* c, const int32_t* delta, int32_t V,
                            int32_t E, int32_t D, float tau, float damping, int32_t iters, int32_t threads,
                            float* belief) {
    const int reach = std::max((int)std::ceil(tau) - 1, 0);
    std::vector<float> msg(2 * (size_t)E * D, 0.0f);  // 2 * e: to edges[e][0], 2 * e + 1: to edges[e][1]
    std::vector<int> start(V + 1, 0), incoming(2 * (size_t)E);  // messages to every node
    for (int m = 0; m < 2 * E; m++) start[edges[m] + 1]++;
    for (int v = 0; v < V; v++) start[v + 1] += start[v];
    std::vector<int> pos(start.begin(), start.end() - 1);
    for (int m = 0; m < 2 * E; m++) incoming[pos[edges[m]]++] = m;

    Barrier barrier(threads);
    parallel_rows(threads, threads, [&](int t, int, int) {
        const int v0 = (int)((int64_t)V * t / threads), v1 = (int)((int64_t)V * (t + 1) / threads);
        const int e0 = (int)((int64_t)E * t / threads), e1 = (int)((int64_t)E * (t + 1) / threads);
        std::vector<float> buf(3 * (size_t)D + 2 * reach), to0(D), to1(D);
        for (int it = 0;; it++) {
            for (int v = v0; v < v1; v++) {
                float* b = belief + (size_t)v * D;
                std::copy(U + (size_t)v * D, U + (size_t)(v + 1) * D, b);
                for (int k = start[v]; k < start[v + 1]; k++) {
                    const float* m = &msg[(size_t)incoming[k] * D];
                    for (int d = 0; d < D; d++) b[d] += m[d];
                }
            }
            if (it == iters) break;
            barrier.wait();
            for (int e = e0; e < e1; e++) {
                float *m0 = &msg[2 * (size_t)e * D], *m1 = m0 + D;
                const float *b0 = belief + (size_t)edges[2 * e] * D, *b1 = belief + (size_t)edges[2 * e + 1] * D;
                message(b1, m1, D, c[e], delta[e], tau, reach, buf.data(), to0.data());
                message(b0, m0, D, c[e], delta[e], tau, reach, buf.data(), to1.data());
                for (int d = 0; d < D; d++) m0[d] = damping * m0[d] + (1 - damping) * to0[d];
                for (int d = 0; d < D; d++) m1[d] = damping * m1[d] + (1 - damping) * to1[d];
            }
            barrier.wait();
        }
    });
}
