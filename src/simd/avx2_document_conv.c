#include "simd_kernels.h"

#if defined(_M_X64) || defined(__x86_64__)
#include "parallel_internal.h"
#include <immintrin.h>
#include <string.h>

#if defined(__GNUC__) || defined(__clang__)
#define LW_DOC_AVX2 __attribute__((target("avx2,no-fma")))
#else
#define LW_DOC_AVX2
#endif

/* Apply each tap in canonical order. For stride two, two adjacent loads
 * contain eight even columns. The final load must stay in the input row. */
LW_DOC_AVX2
void lw_avx2_depthwise_strided_f32(const float* input, const float* weights,
                                  const float* bias, float* output, const int32_t in[4],
                                  const int32_t out[4], uint32_t kernel, uint32_t sy, uint32_t sx) {
    const size_t height = (size_t)in[2], width = (size_t)in[3];
    const size_t oh = (size_t)out[2], ow = (size_t)out[3], pad = kernel / 2u;
    for (size_t plane = 0; plane < (size_t)in[0] * in[1]; ++plane) {
        size_t channel = plane % (size_t)in[1];
        const float* w = weights + channel * kernel * kernel;
        const float* src = input + plane * height * width;
        float* dst = output + plane * oh * ow;
        float initial = bias ? bias[channel] : 0.0f;
        for (size_t y = 0; y < oh; ++y) {
            float* row = dst + y * ow;
            for (size_t x = 0; x < ow; ++x) row[x] = initial;
            for (size_t ky = 0; ky < kernel; ++ky) {
                size_t iy = y * sy + ky - pad;
                if (iy >= height) continue;
                const float* line = src + iy * width;
                for (size_t kx = 0; kx < kernel; ++kx) {
                    float weight = w[ky * kernel + kx];
                    __m256 scale = _mm256_set1_ps(weight);
                    size_t x = kx < pad ? (pad - kx + sx - 1u) / sx : 0u;
                    size_t ix = x * sx + kx - pad;
                    for (; x + 8u <= ow && ix + 8u * sx <= width; x += 8u, ix += 8u * sx) {
                        __m256 v = _mm256_loadu_ps(line + ix);
                        if (sx == 2u) {
                            __m256 b = _mm256_loadu_ps(line + ix + 8u);
                            v = _mm256_shuffle_ps(v, b, _MM_SHUFFLE(2, 0, 2, 0));
                            v = _mm256_castpd_ps(_mm256_permute4x64_pd(
                                _mm256_castps_pd(v), _MM_SHUFFLE(3, 1, 2, 0)));
                        }
                        _mm256_storeu_ps(row + x, _mm256_add_ps(_mm256_loadu_ps(row + x),
                                                               _mm256_mul_ps(v, scale)));
                    }
                    for (; x < ow && ix < width; ++x, ix += sx) row[x] += line[ix] * weight;
                }
            }
        }
    }
}

/* Pack just one spatial panel per worker. Reuse it across all OIHW filters,
 * retaining the canonical input channel, kernel row, kernel column order. */
enum { PIXELS = 64, DEPTH = 96 };

typedef struct {
    const float *input, *weights, *bias;
    float* output;
    size_t height, width, out_width, plane, depth, channels;
    size_t kh, kw, stride, dilation;
} document_conv;

static void pack_row(const document_conv* c, size_t k, size_t start, size_t count, float* dst) {
    const size_t area = c->kh * c->kw;
    const float* src = c->input + (k / area) * c->height * c->width;
    if (area == 1u) {
        memcpy(dst, src + start, count * sizeof(float));
    } else {
        const size_t pad = (c->kw / 2u) * c->dilation;
        const size_t ky = (k / c->kw) % c->kh;
        const size_t kx = k % c->kw;
        size_t i = 0;
        while (i < count) {
            const size_t x = (start + i) % c->out_width;
            const size_t y = (start + i) / c->out_width;
            const size_t iy = y * c->stride + ky * c->dilation - (c->kh / 2u) * c->dilation;
            const size_t ix = x * c->stride + kx * c->dilation;
            size_t n = c->out_width - x;
            if (n > count - i) n = count - i;
            /* Unsigned underflow at the top/left also fails the extent check. */
            if (iy >= c->height) {
                memset(dst + i, 0, n * sizeof(float));
            } else if (c->stride == 1u && ix >= pad && ix - pad + n <= c->width) {
                memcpy(dst + i, src + iy * c->width + (ix - pad), n * sizeof(float));
            } else {
                const float* row = src + iy * c->width;
                for (size_t j = 0; j < n; ++j) {
                    size_t col = ix + j * c->stride - pad;
                    dst[i + j] = col < c->width ? row[col] : 0.0f;
                }
            }
            i += n;
        }
    }
    if (count < PIXELS) memset(dst + count, 0, (PIXELS - count) * sizeof(float));
}

LW_DOC_AVX2
static void run_tiles(void* opaque, uint32_t worker, uint32_t workers) {
    const document_conv* c = (const document_conv*)opaque;
    float panel[DEPTH * PIXELS];
    const size_t tiles = (c->plane + PIXELS - 1u) / PIXELS;
    const size_t end = tiles * (worker + 1u) / workers;
    for (size_t tile = tiles * worker / workers; tile < end; ++tile) {
        const size_t start = tile * PIXELS;
        const size_t count = c->plane - start < PIXELS ? c->plane - start : PIXELS;
        for (size_t base = 0; base < c->depth; base += DEPTH) {
            const size_t depth = c->depth - base < DEPTH ? c->depth - base : DEPTH;
            for (size_t k = 0; k < depth; ++k)
                pack_row(c, base + k, start, count, panel + k * PIXELS);
            for (size_t oc = 0; oc < c->channels; oc += 4u) {
                const float* w = c->weights + oc * c->depth + base;
                for (size_t x = 0; x < count; x += 16u) {
                    float* dst = c->output + oc * c->plane + start + x;
                    float tail[4 * 16];
                    const int partial = count - x < 16u;
                    const size_t pitch = partial ? 16u : c->plane;
                    float* block = partial ? tail : dst;
                    if (partial && base != 0u) memset(tail, 0, sizeof(tail));
                    __m256 lo[4], hi[4];
                    for (size_t j = 0; j < 4u; ++j) {
                        if (base == 0u) {
                            lo[j] = hi[j] = _mm256_set1_ps(c->bias ? c->bias[oc + j] : 0.0f);
                        } else {
                            if (partial) memcpy(tail + j * pitch, dst + j * c->plane, (count - x) * sizeof(float));
                            lo[j] = _mm256_loadu_ps(block + j * pitch);
                            hi[j] = _mm256_loadu_ps(block + j * pitch + 8u);
                        }
                    }
                    for (size_t k = 0; k < depth; ++k) {
                        const float* a = panel + k * PIXELS + x;
                        __m256 left = _mm256_loadu_ps(a);
                        __m256 right = _mm256_loadu_ps(a + 8u);
                        for (size_t j = 0; j < 4u; ++j) {
                            __m256 weight = _mm256_set1_ps(w[j * c->depth + k]);
                            lo[j] = _mm256_add_ps(lo[j], _mm256_mul_ps(left, weight));
                            hi[j] = _mm256_add_ps(hi[j], _mm256_mul_ps(right, weight));
                        }
                    }
                    for (size_t j = 0; j < 4u; ++j) {
                        _mm256_storeu_ps(block + j * pitch, lo[j]);
                        _mm256_storeu_ps(block + j * pitch + 8u, hi[j]);
                        if (partial) memcpy(dst + j * c->plane, tail + j * pitch, (count - x) * sizeof(float));
                    }
                }
            }
        }
    }
}

LW_DOC_AVX2
void lw_avx2_document_conv_f32(const float* input, const float* weights, const float* bias,
                              float* output, const int32_t in[4], const int32_t out[4],
                              uint32_t kh, uint32_t kw, uint32_t stride, uint32_t dilation,
                              lw_thread_pool* pool) {
    document_conv c = {input, weights, bias, output, (size_t)in[2], (size_t)in[3],
        (size_t)out[3], (size_t)out[2] * out[3], (size_t)in[1] * kh * kw,
        (size_t)out[1], kh, kw, stride, dilation};
    uint32_t workers = lw_thread_pool_worker_count(pool);
    size_t tiles = (c.plane + PIXELS - 1u) / PIXELS;
    if (tiles < workers) workers = (uint32_t)tiles;
    if (c.plane * c.channels < 2000000u / c.depth) workers = 1u;
    lw_thread_pool_run(pool, workers, run_tiles, &c);
}
#endif
