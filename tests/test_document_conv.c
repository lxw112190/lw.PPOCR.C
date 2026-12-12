#include "cpu_features.h"
#include "parallel_internal.h"
#include "simd_kernels.h"

#include <stdio.h>
#include <stdlib.h>

#if defined(_M_X64) || defined(__x86_64__)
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
