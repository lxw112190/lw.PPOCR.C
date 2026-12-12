#include "lw_infer.h"
#include "error_internal.h"
#include "executor_internal.h"
#include "session_internal.h"

#include <math.h>
#include <stdlib.h>

enum { DOC_SIDE = 224, DOC_PLANE = DOC_SIDE * DOC_SIDE, DOC_ELEMENTS = 3 * DOC_PLANE };

struct lw_document_orientation {
    lw_model* model;
    lw_session* session;
    uint32_t classes;
    float input[DOC_ELEMENTS];
};

void lw_document_orientation_free(lw_document_orientation* orientation) {
    if (orientation == NULL) return;
    lw_session_free(orientation->session);
    lw_model_free(orientation->model);
    free(orientation);
}

static lw_status create_classifier(const char* model_path_utf8, uint32_t classes,
                                   lw_document_orientation** out, lw_error* error) {
    lw_document_orientation* orientation;
    lw_tensor_desc desc;
    lw_status status;
    if (out == NULL) {
        lw_set_error(error, LW_STATUS_INVALID_ARGUMENT, "document orientation output is required");
        return LW_STATUS_INVALID_ARGUMENT;
    }
    *out = NULL;
    orientation = (lw_document_orientation*)calloc(1u, sizeof(*orientation));
    if (orientation == NULL) {
        lw_set_error(error, LW_STATUS_OUT_OF_MEMORY, "unable to allocate document orientation");
        return LW_STATUS_OUT_OF_MEMORY;
    }
    status = lw_model_load(model_path_utf8, NULL, &orientation->model, error);
    if (status == LW_STATUS_OK) {
        lw_tensor_desc_init(&desc);
        desc.dtype = LW_DTYPE_F32;
        desc.rank = 4u;
        desc.dimensions[0] = 1;
        desc.dimensions[1] = 3;
        desc.dimensions[2] = DOC_SIDE;
        desc.dimensions[3] = DOC_SIDE;
        status = lw_session_create_document(orientation->model, &desc, 1u, NULL, &orientation->session, error);
    }
    if (status == LW_STATUS_OK) {
        lw_tensor_desc_init(&desc);
        if (lw_session_get_output_desc(orientation->session, 0u, &desc) != LW_STATUS_OK ||
            desc.dtype != LW_DTYPE_F32 || desc.rank != 2u ||
            desc.dimensions[0] != 1 || desc.dimensions[1] != (int32_t)classes) {
            status = LW_STATUS_INVALID_SHAPE;
            lw_set_error(error, status, "document classifier output shape mismatch");
        }
    }
    if (status == LW_STATUS_OK) {
        orientation->classes = classes;
        *out = orientation;
    }
    else lw_document_orientation_free(orientation);
    return status;
}

lw_status lw_document_orientation_create(const char* path, lw_document_orientation** out,
                                         lw_error* error) {
    return create_classifier(path, 4u, out, error);
}

lw_status lw_table_classifier_create(const char* path, lw_document_orientation** out,
                                     lw_error* error) {
    return create_classifier(path, 2u, out, error);
}

static double source_position(uint32_t pixel, uint32_t source, uint64_t resized) {
    const uint64_t crop_start = (resized - DOC_SIDE) / 2u;
    const double position = ((double)(crop_start + pixel) + 0.5) * source / (double)resized - 0.5;
    return fmin(fmax(position, 0.0), (double)(source - 1u));
}

static lw_status classify_bgr_u8(
    lw_document_orientation* orientation, const uint8_t* source, uint64_t source_bytes,
    uint32_t width, uint32_t height, uint32_t stride, uint32_t* degrees, float* score,
    uint32_t classes, lw_error* error) {
    static const float mean[] = {0.485f, 0.456f, 0.406f};
    static const float std[] = {0.229f, 0.224f, 0.225f};
    float output[4];
    uint32_t best = 0u;
    lw_status status;
    if (orientation == NULL || orientation->classes != classes ||
        source == NULL || degrees == NULL || score == NULL ||
        width == 0u || height == 0u || (uint64_t)width * 3u > stride ||
        (uint64_t)(height - 1u) * stride + (uint64_t)width * 3u > source_bytes ||
        (uint64_t)(height - 1u) * stride + (uint64_t)width * 3u > SIZE_MAX) {
        lw_set_error(error, LW_STATUS_INVALID_ARGUMENT, "invalid document orientation image or output");
        return LW_STATUS_INVALID_ARGUMENT;
    }
    const uint32_t shorter = width < height ? width : height;
    const uint64_t resized_width = ((uint64_t)width * 256u + shorter / 2u) / shorter;
    const uint64_t resized_height = ((uint64_t)height * 256u + shorter / 2u) / shorter;
    /* Match the upstream short-side resize and center crop without allocating
     * a resized page. Read the BGR channels in reverse order for RGB NCHW. */
    for (uint32_t y = 0u; y < DOC_SIDE; ++y) {
        const double sy = source_position(y, height, resized_height);
        const uint32_t y0 = (uint32_t)sy;
        const uint32_t y1 = y0 < height - 1u ? y0 + 1u : y0;
        const uint8_t* top = source + (size_t)y0 * stride;
        const uint8_t* bottom = source + (size_t)y1 * stride;
        for (uint32_t x = 0u; x < DOC_SIDE; ++x) {
            const double sx = source_position(x, width, resized_width);
            const uint32_t x0 = (uint32_t)sx;
            const uint32_t x1 = x0 < width - 1u ? x0 + 1u : x0;
            for (uint32_t c = 0u; c < 3u; ++c) {
                const size_t left = (size_t)x0 * 3u + (2u - c);
                const size_t right = (size_t)x1 * 3u + (2u - c);
                const double a = top[left] + (top[right] - top[left]) * (sx - x0);
                const double b = bottom[left] + (bottom[right] - bottom[left]) * (sx - x0);
                const float pixel = (float)floor(a + (b - a) * (sy - y0) + 0.5);
                orientation->input[c * DOC_PLANE + y * DOC_SIDE + x] =
                    (pixel / 255.0f - mean[c]) / std[c];
            }
        }
    }
    status = lw_execute_session_f32(orientation->session, orientation->input, DOC_ELEMENTS,
                                    output, classes, error);
    if (status != LW_STATUS_OK) return status;
    for (uint32_t i = 0u; i < classes; ++i) {
        if (!isfinite(output[i]) || output[i] < 0.0f || output[i] > 1.0f) {
            lw_set_error(error, LW_STATUS_INVALID_ARGUMENT, "invalid document orientation probability");
            return LW_STATUS_INVALID_ARGUMENT;
        }
        if (output[i] > output[best]) best = i;
    }
    *degrees = classes == 4u ? best * 90u : best;
    *score = output[best];
    return LW_STATUS_OK;
}

lw_status lw_document_orientation_classify_bgr_u8(
    lw_document_orientation* orientation, const uint8_t* source, uint64_t source_bytes,
    uint32_t width, uint32_t height, uint32_t stride, uint32_t* degrees, float* score,
    lw_error* error) {
    return classify_bgr_u8(orientation, source, source_bytes, width, height, stride,
                           degrees, score, 4u, error);
}

lw_status lw_table_classifier_classify_bgr_u8(
    lw_document_orientation* classifier, const uint8_t* source, uint64_t source_bytes,
    uint32_t width, uint32_t height, uint32_t stride, uint32_t* label, float* score,
    lw_error* error) {
    return classify_bgr_u8(classifier, source, source_bytes, width, height, stride,
                           label, score, 2u, error);
}
