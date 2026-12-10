// Matching costs of the regions (boxes around their triangles are shifted along the rows and compared with the other
// image) and belief propagation between them.
// Plain C interface for ctypes; mesh_search.py compiles this file on first use.

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <functional>
#include <limits>
#include <mutex>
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

// Threads that wait for work, so that they are not started again for every call. A job never waits for a free thread
// (the jobs of one call wait for each other, see Barrier): if there is none, a new one is started.
class Pool {
public:
    void add(std::function<void()> job) {
        std::lock_guard<std::mutex> lock(mutex);
        jobs.push_back(std::move(job));
        if ((int)jobs.size() > idle) {
            idle++;
            std::thread([this] { work(); }).detach();
        }
        wake.notify_one();
    }

private:
    void work() {
        std::unique_lock<std::mutex> lock(mutex);
        for (;;) {
            wake.wait(lock, [this] { return !jobs.empty(); });
            std::function<void()> job = std::move(jobs.front());
            jobs.pop_front();
            idle--;
            lock.unlock();
            job();
            job = nullptr;
            lock.lock();
            idle++;
        }
    }

    std::mutex mutex;
    std::condition_variable wake;
    std::deque<std::function<void()>> jobs;
    int idle = 0;  // threads that are not in a job
};

// f(thread, first row, end row) on every thread
void parallel_rows(int H, int threads, const std::function<void(int, int, int)>& f) {
    static Pool* pool = new Pool;  // never deleted: its threads run until the end of the process
    std::mutex mutex;
    std::condition_variable done;
    int left = threads - 1;
    const auto part = [&](int t) { f(t, (int)((int64_t)H * t / threads), (int)((int64_t)H * (t + 1) / threads)); };
    for (int t = 1; t < threads; t++)
        pool->add([&, t] {
            part(t);
            std::lock_guard<std::mutex> lock(mutex);
            if (--left == 0) done.notify_one();
        });
    part(0);
    std::unique_lock<std::mutex> lock(mutex);
    done.wait(lock, [&] { return left == 0; });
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

// Pixels x0..x1-1 of a row that a point sees, with their weight
struct Run {
    int32_t y, x0, x1, point;
    float w;
};

// The costs of LANES disparities are calculated together, the largest one first: lane k is d0 + LANES - 1 - k.
const int LANES = 8;

#if defined(__x86_64__)
__attribute__((target("avx2"))) void fill_table_avx2(const uint32_t* ref, const uint32_t* other, int x, int W, int d0,
                                                     int32_t* table) {
    const __m256i bits = _mm256_setr_epi8(0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,  //
                                          0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4);
    const __m256i low = _mm256_set1_epi8(15), one8 = _mm256_set1_epi8(1), one16 = _mm256_set1_epi16(1);
    __m256i sum = _mm256_loadu_si256((const __m256i*)(table + LANES * (size_t)x));
    for (; x < W; x++) {
        const __m256i v = _mm256_xor_si256(_mm256_set1_epi32((int)ref[x]),
                                           _mm256_loadu_si256((const __m256i*)(other + x - d0 - (LANES - 1))));
        const __m256i count = _mm256_add_epi8(_mm256_shuffle_epi8(bits, _mm256_and_si256(v, low)),
                                              _mm256_shuffle_epi8(bits, _mm256_and_si256(_mm256_srli_epi16(v, 4), low)));
        sum = _mm256_add_epi32(sum, _mm256_madd_epi16(_mm256_maddubs_epi16(count, one8), one16));
        _mm256_storeu_si256((__m256i*)(table + LANES * (size_t)(x + 1)), sum);
    }
}

__attribute__((target("avx2"))) void add_runs_avx2(const Run* runs, int n, const int32_t* table, float* cost) {
    for (const Run* r = runs; r < runs + n; r++) {
        const __m256i sum = _mm256_sub_epi32(_mm256_loadu_si256((const __m256i*)(table + LANES * (size_t)r->x1)),
                                             _mm256_loadu_si256((const __m256i*)(table + LANES * (size_t)r->x0)));
        float* c = cost + LANES * (size_t)r->point;
        _mm256_storeu_ps(c, _mm256_add_ps(_mm256_loadu_ps(c),
                                          _mm256_mul_ps(_mm256_set1_ps(r->w), _mm256_cvtepi32_ps(sum))));
    }
}

const bool AVX2 = __builtin_cpu_supports("avx2");
#endif

// table (W + 1, LANES): different bits of ref and other in the pixels < x of a row, ``out_bits`` where the match falls
// outside the other image.
void fill_table(const uint32_t* ref, const uint32_t* other, int W, int d0, int out_bits, int32_t* table) {
    std::fill(table, table + LANES, 0);
    const auto scalar = [&](int x, int end) {
        for (; x < end; x++)
            for (int k = 0; k < LANES; k++) {
                const int from = x - d0 - (LANES - 1 - k);
                table[LANES * (size_t)(x + 1) + k] =
                    table[LANES * (size_t)x + k] + (from < 0 ? out_bits : __builtin_popcount(ref[x] ^ other[from]));
            }
    };
    const int inside = std::min(d0 + LANES - 1, W);  // from here on, all matches are inside
    scalar(0, inside);
#if defined(__x86_64__)
    if (AVX2) return fill_table_avx2(ref, other, inside, W, d0, table);
#endif
    scalar(inside, W);
}

// cost (points, LANES) += w * sum over the run
void add_runs(const Run* runs, int n, const int32_t* table, float* cost) {
#if defined(__x86_64__)
    if (AVX2) return add_runs_avx2(runs, n, table, cost);
#endif
    for (const Run* r = runs; r < runs + n; r++)
        for (int k = 0; k < LANES; k++)
            cost[LANES * (size_t)r->point + k] +=
                r->w * (table[LANES * (size_t)r->x1 + k] - table[LANES * (size_t)r->x0 + k]);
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

inline __attribute__((always_inline)) float smaller(float a, float b) { return a < b ? a : b; }

#define INLINE inline __attribute__((always_inline))

INLINE float minimum(const float* v, int n) {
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
template <class Minimum>
INLINE void message(const float* __restrict belief, const float* __restrict back, int D, float c, int delta, float tau,
                    int reach, float* __restrict buf, float* __restrict out, const Minimum& minimum) {
    const float inf = std::numeric_limits<float>::infinity();
    const int r = std::min(delta, D - 1), pad = r + reach;
    std::fill(buf, buf + pad, inf);
    std::fill(buf + pad + D, buf + 2 * pad + D, inf);
    for (int d = 0; d < D; d++) buf[pad + d] = belief[d] - back[d];
    const float lowest = minimum(buf + pad, D);

    // dead zone: buf[i] = minimum of buf[i .. i + 2 * r], by doubling the width
    const int size = D + 2 * pad, full = 2 * r + 1;
    int width = 1;
    const auto widen = [&](int by) __attribute__((always_inline)) {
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

// Both messages along an edge, m0 to the node with belief b0 and m1 to the other one. buf: 5 * D + 2 * reach values.
template <class Minimum>
INLINE void update_edge(const float* b0, const float* b1, float* __restrict m0, float* __restrict m1, int D, float c,
                        int delta, float tau, int reach, float damping, float* __restrict buf, const Minimum& minimum) {
    float *__restrict to0 = buf + 3 * (size_t)D + 2 * reach, *__restrict to1 = to0 + D;
    message(b1, m1, D, c, delta, tau, reach, buf, to0, minimum);
    message(b0, m0, D, c, delta, tau, reach, buf, to1, minimum);
    for (int d = 0; d < D; d++) m0[d] = damping * m0[d] + (1 - damping) * to0[d];
    for (int d = 0; d < D; d++) m1[d] = damping * m1[d] + (1 - damping) * to1[d];
}

INLINE void add_to(float* __restrict sum, const float* __restrict v, int n) {
    for (int i = 0; i < n; i++) sum[i] += v[i];
}

// The same code for every processor, and for those with AVX2
void update_edge_plain(const float* b0, const float* b1, float* m0, float* m1, int D, float c, int delta, float tau,
                       int reach, float damping, float* buf) {
    update_edge(b0, b1, m0, m1, D, c, delta, tau, reach, damping, buf, minimum);
}
void add_to_plain(float* sum, const float* v, int n) { add_to(sum, v, n); }

#if defined(__x86_64__)
__attribute__((target("avx2"))) float minimum_avx2(const float* v, int n) {
    if (n < 8) return minimum(v, n);
    __m256 low = _mm256_loadu_ps(v);
    for (int i = 8; i + 8 <= n; i += 8) low = _mm256_min_ps(low, _mm256_loadu_ps(v + i));
    low = _mm256_min_ps(low, _mm256_loadu_ps(v + n - 8));
    __m128 half = _mm_min_ps(_mm256_castps256_ps128(low), _mm256_extractf128_ps(low, 1));
    half = _mm_min_ps(half, _mm_movehl_ps(half, half));
    return _mm_cvtss_f32(_mm_min_ss(half, _mm_shuffle_ps(half, half, 1)));
}
__attribute__((target("avx2"))) void update_edge_avx2(const float* b0, const float* b1, float* m0, float* m1, int D,
                                                      float c, int delta, float tau, int reach, float damping,
                                                      float* buf) {
    update_edge(b0, b1, m0, m1, D, c, delta, tau, reach, damping, buf, minimum_avx2);
}
__attribute__((target("avx2"))) void add_to_avx2(float* sum, const float* v, int n) { add_to(sum, v, n); }
#endif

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

// Census code of every pixel of g (H, W): bit = neighbour brighter than the centre, the border is replicated.
void census(const float* g, int32_t H, int32_t W, int32_t threads, uint32_t* code) {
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

}  // namespace

// Reduces image (H, W, 3) to h = H / shrink, w = W / shrink by averaging blocks: small (h, w, 3). code (h, w): census code
// of every reduced pixel, bit = neighbour brighter than the centre (gray values, not rounded; the border is replicated).
API void reduce_census(const uint8_t* image, int32_t H, int32_t W, int32_t shrink, int32_t threads, uint8_t* small,
                       uint32_t* code) {
    const int h = H / shrink, w = W / shrink, n = shrink * shrink;
    std::vector<float> gray((size_t)h * w);
    parallel_rows(h, threads, [&](int, int y0, int y1) {
        std::vector<int32_t> sum(3 * (size_t)w);
        for (int y = y0; y < y1; y++) {
            std::fill(sum.begin(), sum.end(), 0);
            for (int j = 0; j < shrink; j++) {
                const uint8_t* row = image + (size_t)(y * shrink + j) * W * 3;
                for (int x = 0; x < w; x++)
                    for (int i = 0; i < shrink; i++, row += 3)
                        for (int k = 0; k < 3; k++) sum[3 * x + k] += row[k];
            }
            for (int x = 0; x < w; x++) {
                const int32_t* s = &sum[3 * (size_t)x];
                gray[(size_t)y * w + x] = 0.299f * s[0] + 0.587f * s[1] + 0.114f * s[2];
                for (int k = 0; k < 3; k++) small[((size_t)y * w + x) * 3 + k] = (uint8_t)((s[k] + n / 2) / n);
            }
        }
    });
    census(gray.data(), h, w, threads, code);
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

// Cost in [0, 1] of every point of a split mesh (split_points in region_stereo.cpp) for the disparities 0..D-1: U (V, D).
// src (V, 2), origin (V,): the points, and which of them are copies of the same one; tris (T, 3); map (H, W): triangle of
// every pixel, -1 = none.
// A point compares the square of ``half`` px to each side, with weight 1 in the inner square of half this size and
// ``ring`` in the rest, but only the triangles it is connected to inside the square: from its own ones across common
// edges, never through those of its other copies. The pixels it does not see count as ``outside`` (no evidence).
API void connected_costs(const uint32_t* ref, const uint32_t* other, int32_t H, int32_t W, const float* src,
                         const int32_t* origin, int32_t V, const int32_t* tris, int32_t T, const int32_t* map, int32_t D,
                         float half, float ring, float outside, int32_t threads, float* U) {
    const int out_bits = (int)(outside * BITS + 0.5f);
    // triangles of every original point, and the triangles across the edges of each triangle (-1 = none)
    const int N = V ? *std::max_element(origin, origin + V) + 1 : 0;
    std::vector<int> first(N + 1, 0), corners(3 * (size_t)T), across(3 * (size_t)T, -1);
    for (int c = 0; c < 3 * T; c++) first[origin[tris[c]] + 1]++;
    for (int v = 0; v < N; v++) first[v + 1] += first[v];
    std::vector<int> fill(first.begin(), first.end() - 1);
    for (int c = 0; c < 3 * T; c++) corners[fill[origin[tris[c]]]++] = c;
    const auto next_corner = [](int c) { return c % 3 == 2 ? c - 2 : c + 1; };
    for (int c = 0; c < 3 * T; c++) {
        const int a = tris[c], b = tris[next_corner(c)];
        for (int i = first[origin[a]]; i < first[origin[a] + 1]; i++) {
            const int t = corners[i] / 3, *p = tris + 3 * (size_t)t;
            if (t != c / 3 && tris[corners[i]] == a && (p[0] == b || p[1] == b || p[2] == b)) across[c] = t;
        }
    }

    std::vector<std::vector<Run>> found(threads);
    std::vector<float> unseen(V);  // share of the square
    parallel_rows(V, threads, [&](int thread, int v0, int v1) {
        std::vector<int> seen(T, -1), blocked(T, -1), queue;
        std::vector<Run>& runs = found[thread];
        for (int v = v0; v < v1; v++) {
            const double x = src[2 * v], y = src[2 * v + 1], r = half / 2;
            const double in[6] = {x - r, y - r, x + r, y + r, x + r, y + r};
            const Box inner = make_box(in, 1.0, H, W), outer = make_box(in, 2.0, H, W);
            const double total = (1 - ring) * inner.size() + ring * outer.size();
            queue.clear();
            for (int i = first[origin[v]]; i < first[origin[v] + 1]; i++) {
                const int t = corners[i] / 3;
                if (tris[corners[i]] == v) {
                    seen[t] = v;
                    queue.push_back(t);
                } else {
                    blocked[t] = v;
                }
            }
            const auto reaches = [&](int t) {  // does its bounding box touch the square?
                const float *a = src + 2 * tris[3 * t], *b = src + 2 * tris[3 * t + 1], *c = src + 2 * tris[3 * t + 2];
                return std::max({a[0], b[0], c[0]}) >= outer.x0 && std::min({a[0], b[0], c[0]}) < outer.x1 &&
                       std::max({a[1], b[1], c[1]}) >= outer.y0 && std::min({a[1], b[1], c[1]}) < outer.y1;
            };
            for (size_t i = 0; i < queue.size(); i++)
                for (int k = 0; k < 3; k++) {
                    const int t = across[3 * (size_t)queue[i] + k];
                    if (t < 0 || seen[t] == v || blocked[t] == v || !reaches(t)) continue;
                    seen[t] = v;
                    queue.push_back(t);
                }
            double visible = 0;
            const auto add = [&](const Box& b, double weight) {
                for (int row = b.y0; row < b.y1; row++) {
                    const int32_t* m = map + (size_t)row * W;
                    for (int i = b.x0; i < b.x1;) {
                        const auto sees = [&](int px) { return m[px] >= 0 && seen[m[px]] == v; };
                        if (!sees(i)) {
                            i++;
                            continue;
                        }
                        const int from = i;
                        while (i < b.x1 && sees(i)) i++;
                        runs.push_back({row, from, i, v, (float)(weight / (BITS * total))});
                        visible += weight * (i - from);
                    }
                }
            };
            add(inner, 1 - ring);
            add(outer, ring);
            unseen[v] = (float)(1 - visible / total);
        }
    });
    // counting sort by row
    std::vector<int> start(H + 1, 0);
    for (const auto& runs : found)
        for (const Run& r : runs) start[r.y + 1]++;
    for (int y = 0; y < H; y++) start[y + 1] += start[y];
    std::vector<Run> sorted(start[H]);
    std::vector<int> pos(start.begin(), start.end() - 1);
    for (const auto& runs : found)
        for (const Run& r : runs) sorted[pos[r.y]++] = r;

    std::atomic<int> next(0);
    parallel_rows(threads, threads, [&](int, int, int) {
        std::vector<int32_t> table(LANES * (size_t)(W + 1));
        std::vector<float> cost(LANES * (size_t)V);
        for (int d0; (d0 = LANES * next++) < D;) {
            for (int v = 0; v < V; v++)
                std::fill_n(&cost[LANES * (size_t)v], LANES, unseen[v] * out_bits / BITS);
            for (int y = 0; y < H; y++) {
                if (start[y] == start[y + 1]) continue;
                fill_table(ref + (size_t)y * W, other + (size_t)y * W, W, d0, out_bits, table.data());
                add_runs(&sorted[start[y]], start[y + 1] - start[y], table.data(), cost.data());
            }
            for (int v = 0; v < V; v++)
                for (int k = 0; k < std::min(LANES, D - d0); k++)
                    U[(size_t)v * D + d0 + k] = cost[LANES * (size_t)v + LANES - 1 - k];
        }
    });
}

// Min-sum loopy belief propagation on a graph of V nodes, see mesh_search.py.
// U (V, D): costs of the nodes; edges (E, 2); c, delta (E,): weight and dead zone. belief (V, D): result.
API void belief_propagation(const float* U, const int32_t* edges, const float* c, const int32_t* delta, int32_t V,
                            int32_t E, int32_t D, float tau, float damping, int32_t iters, int32_t threads,
                            float* belief) {
    const int reach = std::max((int)std::ceil(tau) - 1, 0);
    auto update = update_edge_plain;
    auto add = add_to_plain;
#if defined(__x86_64__)
    if (AVX2) {
        update = update_edge_avx2;
        add = add_to_avx2;
    }
#endif
    static thread_local std::vector<float> memory;  // kept for the next image: getting it from the system takes long
    if (memory.size() < 2 * (size_t)E * D) memory.resize(2 * (size_t)E * D);
    float* const msg = memory.data();  // 2 * e: to edges[e][0], 2 * e + 1: to edges[e][1]
    std::vector<int> start(V + 1, 0), incoming(2 * (size_t)E);  // messages to every node
    for (int m = 0; m < 2 * E; m++) start[edges[m] + 1]++;
    for (int v = 0; v < V; v++) start[v + 1] += start[v];
    std::vector<int> pos(start.begin(), start.end() - 1);
    for (int m = 0; m < 2 * E; m++) incoming[pos[edges[m]]++] = m;

    Barrier barrier(threads);
    parallel_rows(threads, threads, [&](int t, int, int) {
        const int v0 = (int)((int64_t)V * t / threads), v1 = (int)((int64_t)V * (t + 1) / threads);
        const int e0 = (int)((int64_t)E * t / threads), e1 = (int)((int64_t)E * (t + 1) / threads);
        std::vector<float> buf(5 * (size_t)D + 2 * reach);
        std::fill(msg + 2 * (size_t)e0 * D, msg + 2 * (size_t)e1 * D, 0.0f);
        for (int it = 0;; it++) {
            for (int v = v0; v < v1; v++) {
                float* b = belief + (size_t)v * D;
                std::copy(U + (size_t)v * D, U + (size_t)(v + 1) * D, b);
                if (it > 0)  // no messages yet
                    for (int k = start[v]; k < start[v + 1]; k++) add(b, msg + (size_t)incoming[k] * D, D);
            }
            if (it == iters) break;
            barrier.wait();
            for (int e = e0; e < e1; e++) {
                float *m0 = msg + 2 * (size_t)e * D, *m1 = m0 + D;
                const float *b0 = belief + (size_t)edges[2 * e] * D, *b1 = belief + (size_t)edges[2 * e + 1] * D;
                update(b0, b1, m0, m1, D, c[e], delta[e], tau, reach, damping, buf.data());
            }
            barrier.wait();
        }
    });
}
