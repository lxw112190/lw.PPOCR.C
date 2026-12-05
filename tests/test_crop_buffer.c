#include "crop_internal.h"
#include "crop_buffer_internal.h"

#include <stdint.h>
#include <stdlib.h>

static void expect(int condition) {
    if (!condition) {
        abort();
    }
}

static void test_grow_and_reuse(void) {
    lw_crop_buffer buffer;
    lw_error error;
    uint8_t* first;
    uint64_t capacity;

    lw_error_init(&error);
    lw_crop_buffer_init(&buffer, UINT64_C(4096));
    expect(lw_crop_buffer_reserve(&buffer, UINT64_C(1024), &error) == LW_STATUS_OK);
    first = buffer.data;
    capacity = buffer.capacity;
    expect(first != NULL);
    expect(capacity >= UINT64_C(4096));
    expect(lw_crop_buffer_reserve(&buffer, UINT64_C(512), &error) == LW_STATUS_OK);
    expect(buffer.data == first);
    expect(buffer.capacity == capacity);
    expect(lw_crop_buffer_reserve(&buffer, UINT64_C(100000), &error) == LW_STATUS_OK);
    expect(buffer.capacity >= UINT64_C(100000));
    lw_crop_buffer_free(&buffer);
    expect(buffer.data == NULL);
    expect(buffer.capacity == 0u);
    expect(buffer.retained_limit == 0u);
}

static void test_trim(void) {
    lw_crop_buffer buffer;
    lw_error error;

    lw_error_init(&error);
    lw_crop_buffer_init(&buffer, UINT64_C(4096));
    expect(lw_crop_buffer_reserve(&buffer, UINT64_C(1) << 20, &error) == LW_STATUS_OK);
    expect(buffer.capacity >= (UINT64_C(1) << 20));
    lw_crop_buffer_trim_after_request(&buffer);
    expect(buffer.data == NULL);
    expect(buffer.capacity == 0u);
    lw_crop_buffer_free(&buffer);
}

static void test_limit_zero_keeps_buffer(void) {
    lw_crop_buffer buffer;
    lw_error error;

    lw_error_init(&error);
    lw_crop_buffer_init(&buffer, 0u);
    expect(lw_crop_buffer_reserve(&buffer, UINT64_C(4096), &error) == LW_STATUS_OK);
    expect(buffer.data != NULL);
    lw_crop_buffer_trim_after_request(&buffer);
    expect(buffer.data != NULL);
    lw_crop_buffer_free(&buffer);
}

static void test_resample_edge(void) {
    const lw_polygon_point edge[] = {{0, 0}, {0, 0}, {3, 0}, {3, 1}, {3, 5}};
    lw_polygon_point samples[5];
    expect(lw_crop_resample_edge(edge, 5u, samples, 5u) == LW_STATUS_OK);
    expect(samples[0].x == 0.0f && samples[0].y == 0.0f);
    expect(samples[1].x == 2.0f && samples[1].y == 0.0f);
    expect(samples[2].x == 3.0f && samples[2].y == 1.0f);
    expect(samples[3].x == 3.0f && samples[3].y == 3.0f);
    expect(samples[4].x == 3.0f && samples[4].y == 5.0f);
    expect(lw_crop_resample_edge(edge, 2u, samples, 5u) == LW_STATUS_INVALID_SHAPE);
}

static void test_rectify_strip(void) {
    const lw_polygon_point top[] = {{0, 0}, {2, 2}, {4, 0}};
    const lw_polygon_point bottom[] = {{0, 2}, {2, 4}, {4, 2}};
    uint8_t image[5u * 6u * 3u];
    uint8_t output[6u * 2u * 3u];
    uint32_t x, y, w, h;
    for (y = 0u; y < 5u; ++y)
        for (x = 0u; x < 18u; ++x) image[y * 18u + x] = (uint8_t)(y * 30u);
    expect(lw_crop_strip_bgr_u8(image, sizeof(image), 5u, 5u, 18u,
                                top, bottom, 3u, NULL, 0u, &w, &h) == LW_STATUS_OK);
    expect(w == 6u && h == 2u);
    expect(lw_crop_strip_bgr_u8(image, sizeof(image), 5u, 5u, 18u,
                                top, bottom, 3u, output, sizeof(output)-1u, &w, &h) == LW_STATUS_OUT_OF_BOUNDS);
    expect(lw_crop_strip_bgr_u8(image, sizeof(image), 5u, 5u, 18u,
                                top, bottom, 3u, output, sizeof(output), &w, &h) == LW_STATUS_OK);
    expect(output[0] == 25u && output[6] == 65u && output[15] == 25u);
    expect(output[18] == 55u && output[24] == 95u && output[33] == 55u);
}

static void test_split_seal_edges(void) {
    const lw_polygon_point outline[] = {{0, 4}, {4, 1}, {8, 0}, {12, 1}, {16, 4},
                                        {16, 7}, {12, 4}, {8, 3}, {4, 4}, {0, 7}};
    lw_polygon_point top[5], bottom[5];
    uint32_t i;
    expect(lw_crop_split_seal_edges(outline, 10u, top, bottom, 5u) == LW_STATUS_OK);
    expect(top[0].x == 0.0f && top[4].x == 16.0f);
    expect(bottom[0].x == 0.0f && bottom[4].x == 16.0f);
    for (i = 0u; i < 5u; ++i)
        expect(top[i].x == bottom[i].x && bottom[i].y - top[i].y == 3.0f);
}

int main(void) {
    test_split_seal_edges();
    test_rectify_strip();
    test_resample_edge();
    test_grow_and_reuse();
    test_trim();
    test_limit_zero_keeps_buffer();
    return 0;
}
