#include "lw_infer.h"
#include "error_internal.h"
#include "executor_internal.h"
#include "session_internal.h"

#include <limits.h>
#include <math.h>
#include <stdlib.h>

struct lw_document_unwarper {
    lw_model* model;
    lw_session* session;
    float* pixels;
    uint32_t width;
    uint32_t height;
};

void lw_document_unwarper_free(lw_document_unwarper* unwarper) {
    if (unwarper == NULL) return;
    lw_session_free(unwarper->session);
    lw_model_free(unwarper->model);
    free(unwarper->pixels);
    free(unwarper);
}

lw_status lw_document_unwarper_create(const char* path, lw_document_unwarper** out,
                                      lw_error* error) {
    lw_document_unwarper* unwarper;
    lw_status status;
    if (out == NULL) {
        lw_set_error(error, LW_STATUS_INVALID_ARGUMENT, "document unwarper output is required");
        return LW_STATUS_INVALID_ARGUMENT;
    }
    *out = NULL;
    unwarper = (lw_document_unwarper*)calloc(1u, sizeof(*unwarper));
    if (unwarper == NULL) {
        lw_set_error(error, LW_STATUS_OUT_OF_MEMORY, "unable to allocate document unwarper");
        return LW_STATUS_OUT_OF_MEMORY;
    }
    status = lw_model_load(path, NULL, &unwarper->model, error);
    if (status != LW_STATUS_OK) {
        lw_document_unwarper_free(unwarper);
        return status;
    }
    *out = unwarper;
    return LW_STATUS_OK;
}

static lw_status prepare(lw_document_unwarper* unwarper, uint32_t width, uint32_t height,
                         size_t elements, lw_error* error) {
    lw_session* session = NULL;
    lw_tensor_desc desc;
    float* pixels;
    lw_status status;
    if (unwarper->width == width && unwarper->height == height) return LW_STATUS_OK;
    lw_tensor_desc_init(&desc);
    desc.dtype = LW_DTYPE_F32;
    desc.rank = 4u;
    desc.dimensions[0] = 1;
    desc.dimensions[1] = 3;
    desc.dimensions[2] = (int32_t)height;
    desc.dimensions[3] = (int32_t)width;
    status = lw_session_create_document(unwarper->model, &desc, 1u, NULL, &session, error);
    if (status != LW_STATUS_OK) return status;
    lw_tensor_desc_init(&desc);
    if (lw_session_get_output_desc(session, 0u, &desc) != LW_STATUS_OK ||
        desc.dtype != LW_DTYPE_F32 || desc.rank != 4u || desc.dimensions[0] != 1 ||
        desc.dimensions[1] != 3 || desc.dimensions[2] != (int32_t)height ||
        desc.dimensions[3] != (int32_t)width) {
        lw_session_free(session);
        lw_set_error(error, LW_STATUS_INVALID_SHAPE, "UVDoc output must match the input shape");
        return LW_STATUS_INVALID_SHAPE;
    }
    pixels = (float*)malloc(elements * 2u * sizeof(*pixels));
    if (pixels == NULL) {
        lw_session_free(session);
        lw_set_error(error, LW_STATUS_OUT_OF_MEMORY, "unable to allocate UVDoc pixel buffers");
        return LW_STATUS_OUT_OF_MEMORY;
    }
    lw_session_free(unwarper->session);
    free(unwarper->pixels);
    unwarper->session = session;
    unwarper->pixels = pixels;
    unwarper->width = width;
    unwarper->height = height;
    return LW_STATUS_OK;
}

static int image_fits(uint32_t width, uint32_t height, uint32_t stride, uint64_t bytes) {
    uint64_t row = (uint64_t)width * 3u;
    uint64_t required;
    if (width == 0u || height == 0u || row > stride) return 0;
    required = (uint64_t)(height - 1u) * stride + row;
    return required <= bytes && required <= SIZE_MAX;
}

lw_status lw_document_unwarper_run_bgr_u8(
    lw_document_unwarper* unwarper, const uint8_t* source, uint64_t source_bytes,
    uint32_t width, uint32_t height, uint32_t source_stride,
    uint8_t* target, uint64_t target_bytes, uint32_t target_stride, lw_error* error) {
    const uint64_t pixel_count = (uint64_t)width * height;
    size_t plane;
    size_t elements;
    float* input;
    float* output;
    lw_status status;
    uint32_t y;
    if (unwarper == NULL || source == NULL || target == NULL ||
        width > INT32_MAX || height > INT32_MAX ||
        !image_fits(width, height, source_stride, source_bytes) ||
        !image_fits(width, height, target_stride, target_bytes)) {
        lw_set_error(error, LW_STATUS_INVALID_ARGUMENT, "invalid UVDoc BGR buffers or dimensions");
        return LW_STATUS_INVALID_ARGUMENT;
    }
    if (pixel_count > UINT64_C(40000000) || pixel_count > SIZE_MAX / (6u * sizeof(float))) {
        lw_set_error(error, LW_STATUS_MEMORY_LIMIT, "UVDoc image exceeds pixel buffer limit");
        return LW_STATUS_MEMORY_LIMIT;
    }
    plane = (size_t)pixel_count;
    elements = plane * 3u;
    status = prepare(unwarper, width, height, elements, error);
    if (status != LW_STATUS_OK) return status;
    input = unwarper->pixels;
    output = input + elements;
    for (y = 0u; y < height; ++y) {
        const uint8_t* row = source + (size_t)y * source_stride;
        uint32_t x;
        for (x = 0u; x < width; ++x) {
            size_t i = (size_t)y * width + x;
            uint32_t c;
            for (c = 0u; c < 3u; ++c)
                input[c * plane + i] = row[(size_t)x * 3u + c] * (1.0f / 255.0f);
        }
    }
    status = lw_execute_session_f32(unwarper->session, input, elements, output, elements, error);
    if (status != LW_STATUS_OK) return status;
    for (y = 0u; y < height; ++y) {
        uint8_t* row = target + (size_t)y * target_stride;
        uint32_t x;
        for (x = 0u; x < width; ++x) {
            size_t i = (size_t)y * width + x;
            uint32_t c;
            for (c = 0u; c < 3u; ++c) {
                float pixel = output[c * plane + i] * 255.0f;
                row[(size_t)x * 3u + c] = (uint8_t)fminf(255.0f, fmaxf(0.0f, pixel));
            }
        }
    }
    return LW_STATUS_OK;
}
