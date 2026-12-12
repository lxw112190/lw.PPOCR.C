#include "cpu_features.h"
#include "parallel_internal.h"
#include "simd_kernels.h"
#include "scalar_kernels.h"

#include <stdio.h>
#include <stdlib.h>

#if defined(_M_X64) || defined(__x86_64__)
static int check_strided(int kernel, int sy, int sx, int width) {
    enum { height = 7, channels = 3, batches = 2, max_width = 35 };
    int oh = (height + sy - 1) / sy, ow = (width + sx - 1) / sx;
    int32_t in[] = {batches, channels, height, width}, out[] = {batches, channels, oh, ow};
    int32_t filter[] = {channels, 1, kernel, kernel}, shape[] = {kernel, kernel};
    int32_t stride[] = {sy, sx}, dilation[] = {1, 1};
    int32_t pads[] = {kernel/2, kernel/2, kernel/2, kernel/2};
    float input[batches * channels * height * max_width], result[batches * channels * height * max_width];
    float w[channels * 25], bias[] = {1.0f, 0.5f, -1.0f};
    for (int i = 0; i < batches * channels * height * width; ++i) input[i] = (i % 13 - 5) / 8.0f;
    for (int i = 0; i < channels * kernel * kernel; ++i) w[i] = (i % 11 - 5) / 4.0f;
    if (lw_scalar_conv2d_f32(input, w, bias, channels, result, in, filter, out, shape,
                             stride, dilation, pads, channels) != LW_STATUS_OK) return 0;
    for (int p = 0; p < batches * channels; ++p) {
        for (int y = 0; y < oh; ++y) {
            for (int x = 0; x < ow; ++x) {
                float expected = bias[p % channels];
                for (int k = 0; k < kernel * kernel; ++k) {
                    int iy = y * sy + k / kernel - kernel / 2;
                    int ix = x * sx + k % kernel - kernel / 2;
                    if (iy < 0 || ix < 0 || iy >= height || ix >= width) continue;
                    expected += input[(p * height + iy) * width + ix] *
                                w[(p % channels) * kernel * kernel + k];
                }
                if (result[(p * oh + y) * ow + x] != expected) return 0;
            }
        }
    }
    return 1;
}

static int check_projection(void) {
    enum { batches = 2, rows = 7, inner = 35, cols = 48 };
    float a[batches * rows * inner], b[inner * cols], c[batches * rows * cols];
    for (int i = 0; i < batches * rows * inner; ++i) a[i] = (i % 21 - 8) / 8.0f;
    for (int i = 0; i < inner * cols; ++i) b[i] = (i % 17 - 6) / 4.0f;
    lw_avx2_matmul_shared_f32(a, b, c, batches, rows, inner, cols);
    for (int row = 0; row < batches * rows; ++row) {
        for (int col = 0; col < cols; ++col) {
            float sum = 0.0f;
            for (int k = 0; k < inner; ++k) sum += a[row * inner + k] * b[k * cols + col];
            if (c[row * cols + col] != sum) return 0;
        }
    }
    return 1;
}

static int check(lw_thread_pool* pool, int channels, int h, int w, int kernel, int stride,
                 int dilation, int use_bias) {
    const int oh = (h + stride - 1) / stride, ow = (w + stride - 1) / stride;
    const int32_t in[] = {1, channels, h, w}, out[] = {1, 16, oh, ow};
    const int kh = h == 1 ? 1 : kernel;
    const int depth = channels * kh * kernel;
    float bias[16];
    float* image = malloc((size_t)channels * h * w * sizeof(float));
    float* weights = malloc((size_t)16 * depth * sizeof(float));
    float* result = malloc((size_t)16 * oh * ow * sizeof(float));
    int ok = 0;
    if (!image || !weights || !result) goto done;
    /* Dyadic values keep the reference exact even with compiler contraction. */
    for (int i = 0; i < channels * h * w; ++i) image[i] = (i % 37 - 19) / 32.0f;
    for (int i = 0; i < 16 * depth; ++i) weights[i] = (i % 23 - 10) / 16.0f;
    for (int i = 0; i < 16; ++i) bias[i] = (i - 8) / 8.0f;
    lw_avx2_document_conv_f32(image, weights, use_bias ? bias : NULL, result, in, out,
                              (uint32_t)kh, (uint32_t)kernel, (uint32_t)stride, (uint32_t)dilation, pool);
    for (int oc = 0; oc < 16; ++oc) {
        for (int y = 0; y < oh; ++y) {
            for (int x = 0; x < ow; ++x) {
                float sum = use_bias ? bias[oc] : 0.0f;
                for (int k = 0; k < depth; ++k) {
                    int iy = y * stride + (k / kernel % kh - kh / 2) * dilation;
                    int ix = x * stride + (k % kernel - kernel / 2) * dilation;
                    if (iy < 0 || iy >= h || ix < 0 || ix >= w) continue;
                    sum += image[(k / (kh * kernel) * h + iy) * w + ix] * weights[oc * depth + k];
                }
                if (result[(oc * oh + y) * ow + x] != sum) {
                    fprintf(stderr, "kernel %d stride %d dilation %d mismatch at %d,%d,%d\n",
                            kernel, stride, dilation, oc, y, x);
                    goto done;
                }
            }
        }
    }
    ok = 1;
done:
    free(image);
    free(weights);
    free(result);
    return ok;
}
#endif

int main(void) {
#if defined(_M_X64) || defined(__x86_64__)
    lw_thread_pool* pool;
    int ok;
    if (!lw_simd_level_is_avx2(lw_detect_simd_level())) return 77;
    if (!check_projection()) {
        fprintf(stderr, "batched 4x16 projection mismatch\n");
        return 1;
    }
    for (int w = 1; w <= 35; ++w) {
        if (!check_strided(3, 1, 2, w) || !check_strided(5, 2, 1, w)) {
            fprintf(stderr, "strided depthwise mismatch at width %d\n", w);
            return 1;
        }
    }
    pool = lw_thread_pool_create(3u);
    ok = check(NULL, 97, 9, 9, 1, 1, 1, 1) &&
         check(NULL, 480, 1, 120, 3, 1, 1, 1) &&
         check(pool, 16, 32, 32, 3, 1, 1, 0) &&
         check(pool, 13, 11, 17, 3, 1, 12, 1) &&
         check(pool, 32, 45, 31, 5, 1, 3, 1) &&
         check(pool, 7, 35, 33, 5, 2, 1, 0);
    lw_thread_pool_free(pool);
    return ok ? 0 : 1;
#else
    return 77;
#endif
}
