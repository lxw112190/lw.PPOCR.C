#include "lw_infer.h"
#include "error_internal.h"
#include "db_geometry_internal.h"
#include "executor_internal.h"
#include "session_internal.h"

#include <math.h>
#include <stdlib.h>

struct lw_document_layout {
    lw_model* model;
    lw_session* session;
    float* image;
    uint32_t version;
};

void lw_document_layout_free(lw_document_layout* layout) {
    if (layout == NULL) return;
    lw_session_free(layout->session);
    lw_model_free(layout->model);
    free(layout->image);
    free(layout);
}

typedef struct layout_output_desc {
    uint32_t rank, dtype;
    int32_t dimensions[3];
} layout_output_desc;

static lw_status layout_create(const char* model_path, const lw_session_options* options,
                               uint32_t version, lw_document_layout** out, lw_error* error) {
    static const layout_output_desc v3[] = {
        {2u, LW_DTYPE_F32, {300, 7, 0}}, {1u, LW_DTYPE_I32, {1, 0, 0}},
        {3u, LW_DTYPE_I32, {300, 200, 200}}
    };
    static const layout_output_desc v4[] = {
        {2u, LW_DTYPE_F32, {300, 10, 0}}, {1u, LW_DTYPE_I32, {1, 0, 0}},
        {2u, LW_DTYPE_I64, {1, 300, 0}}, {3u, LW_DTYPE_F32, {1, 300, 300}},
        {3u, LW_DTYPE_F32, {1, 300, 300}}, {2u, LW_DTYPE_F32, {1, 5, 0}}
    };
    const layout_output_desc* expected = version == 4u ? v4 : v3;
    uint32_t output_count = version == 4u ? 6u : 3u;
    lw_document_layout* layout;
    lw_tensor_desc inputs[3], output;
    lw_session_info info;
    lw_status status;
    uint32_t i, d;

    if (out != NULL) *out = NULL;
    if (model_path == NULL || out == NULL) {
        lw_set_error(error, LW_STATUS_INVALID_ARGUMENT, "document layout requires model path and output");
        return LW_STATUS_INVALID_ARGUMENT;
    }
    layout = (lw_document_layout*)calloc(1u, sizeof(*layout));
    if (layout == NULL) {
        lw_set_error(error, LW_STATUS_OUT_OF_MEMORY, "unable to allocate document layout");
        return LW_STATUS_OUT_OF_MEMORY;
    }
    status = lw_model_load(model_path, NULL, &layout->model, error);
    if (status != LW_STATUS_OK) goto fail;
    for (i = 0u; i < 3u; ++i) {
        lw_tensor_desc_init(&inputs[i]);
        inputs[i].dtype = LW_DTYPE_F32;
        inputs[i].rank = i == 1u ? 4u : 2u;
        inputs[i].dimensions[0] = 1;
        inputs[i].dimensions[1] = i == 1u ? 3 : 2;
        if (i == 1u) inputs[i].dimensions[2] = inputs[i].dimensions[3] = 800;
    }
    status = lw_session_create_document(layout->model, inputs, 3u, options, &layout->session, error);
    if (status != LW_STATUS_OK) goto fail;
    lw_session_info_init(&info);
    if (lw_session_get_info(layout->session, &info) != LW_STATUS_OK || info.output_count != output_count)
        goto invalid_output;
    for (i = 0u; i < output_count; ++i) {
        lw_tensor_desc_init(&output);
        if (lw_session_get_output_desc(layout->session, i, &output) != LW_STATUS_OK ||
            output.rank != expected[i].rank || output.dtype != expected[i].dtype) goto invalid_output;
        for (d = 0u; d < output.rank; ++d)
            if (output.dimensions[d] != expected[i].dimensions[d]) goto invalid_output;
    }
    layout->version = version;
    *out = layout;
    return LW_STATUS_OK;

invalid_output:
    status = LW_STATUS_INVALID_FORMAT;
    lw_set_error(error, status, version == 4u ? "model outputs do not match the PP-DocLayoutV4 contract" :
                 "model outputs do not match the PP-DocLayoutV3 contract");
fail:
    lw_document_layout_free(layout);
    return status;
}

lw_status lw_document_layout_create(const char* model_path, lw_document_layout** out,
                                    lw_error* error) {
    return layout_create(model_path, NULL, 3u, out, error);
}

lw_status lw_document_layout_v4_create(const char* model_path, const lw_session_options* options,
                                      lw_document_layout** out, lw_error* error) {
    return layout_create(model_path, options, 4u, out, error);
}

static int layout_valid_inputs(const lw_document_layout* layout, uint32_t version,
                               const float* image, uint64_t elements, const float im_shape[2],
                               const float scale_factor[2]) {
    uint32_t axis;
    if (layout == NULL || layout->version != version || image == NULL || elements != 3u * 800u * 800u ||
        im_shape == NULL || scale_factor == NULL) return 0;
    for (axis = 0u; axis < 2u; ++axis) {
        if (!isfinite(im_shape[axis]) || im_shape[axis] <= 0.0f ||
            !isfinite(scale_factor[axis]) || scale_factor[axis] <= 0.0f) return 0;
    }
    return 1;
}

lw_status lw_document_layout_run_f32(lw_document_layout* layout, const float* image,
                                     uint64_t image_elements, const float im_shape[2],
                                     const float scale_factor[2], float* detections,
                                     uint64_t detection_elements, int32_t* count,
                                     int32_t* masks, uint64_t mask_elements, lw_error* error) {
    const float* inputs[3] = {im_shape, image, scale_factor};
    const uint64_t input_lengths[3] = {2u, 3u * 800u * 800u, 2u};
    void* outputs[3] = {detections, count, masks};
    const uint64_t output_sizes[3] = {300u * 7u * sizeof(float), sizeof(int32_t),
                                      300u * 200u * 200u * sizeof(int32_t)};
    if (!layout_valid_inputs(layout, 3u, image, image_elements, im_shape, scale_factor) ||
        detections == NULL || count == NULL || masks == NULL || detection_elements < 300u * 7u ||
        mask_elements < 300u * 200u * 200u) {
        lw_set_error(error, LW_STATUS_INVALID_ARGUMENT, "invalid PP-DocLayoutV3 input or output buffer");
        return LW_STATUS_INVALID_ARGUMENT;
    }
    return lw_execute_graph(layout->session, inputs, input_lengths, 3u, outputs,
                            output_sizes, 3u, error);
}

lw_status lw_document_layout_v4_run_f32(
    lw_document_layout* layout, const float* image, uint64_t image_elements,
    const float im_shape[2], const float scale_factor[2], lw_document_layout_v4_output* out,
    lw_error* error) {
    const float* inputs[3] = {im_shape, image, scale_factor};
    const uint64_t input_lengths[3] = {2u, 3u * 800u * 800u, 2u};
    void* outputs[6];
    const uint64_t output_sizes[6] = {sizeof(out->detections), sizeof(out->count),
        sizeof(out->query_indices), sizeof(out->precedence), sizeof(out->successor), sizeof(out->deformation)};
    if (!layout_valid_inputs(layout, 4u, image, image_elements, im_shape, scale_factor) || out == NULL) {
        lw_set_error(error, LW_STATUS_INVALID_ARGUMENT, "invalid PP-DocLayoutV4 input or output buffer");
        return LW_STATUS_INVALID_ARGUMENT;
    }
    outputs[0] = out->detections;
    outputs[1] = &out->count;
    outputs[2] = out->query_indices;
    outputs[3] = out->precedence;
    outputs[4] = out->successor;
    outputs[5] = out->deformation;
    return lw_execute_graph(layout->session, inputs, input_lengths, 3u, outputs,
                            output_sizes, 6u, error);
}

typedef struct layout_resize_entry {
    uint32_t index[4];
    float weight[4];
} layout_resize_entry;

static float cubic_weight(float x) {
    const float a = -0.75f;
    x = fabsf(x);
    if (x < 1.0f) return ((a + 2.0f) * x - (a + 3.0f)) * x * x + 1.0f;
    if (x < 2.0f) return ((a * x - 5.0f * a) * x + 8.0f * a) * x - 4.0f * a;
    return 0.0f;
}

static void layout_resize_axis(layout_resize_entry entries[800], uint32_t extent) {
    uint32_t output, tap;
    for (output = 0u; output < 800u; ++output) {
        double coordinate = ((double)output + 0.5) * extent / 800.0 - 0.5;
        int64_t origin = (int64_t)floor(coordinate);
        for (tap = 0u; tap < 4u; ++tap) {
            int64_t index = origin + (int64_t)tap - 1;
            entries[output].weight[tap] = cubic_weight((float)(coordinate - (double)index));
            if (index < 0) index = 0;
            if (index >= extent) index = (int64_t)extent - 1;
            entries[output].index[tap] = (uint32_t)index;
        }
    }
}

static lw_status layout_prepare_bgr(
    lw_document_layout* layout, const uint8_t* source, uint64_t source_bytes,
    uint32_t width, uint32_t height, uint32_t stride, lw_error* error) {
    const uint64_t plane = 800u * 800u;
    layout_resize_entry xs[800], ys[800];
    uint64_t row_bytes = (uint64_t)width * 3u;
    uint32_t y, x, channel;
    if (layout == NULL || source == NULL || width == 0u || height == 0u ||
        row_bytes > stride || (uint64_t)(height - 1u) * stride + row_bytes > source_bytes ||
        (uint64_t)(height - 1u) * stride + row_bytes > SIZE_MAX) {
        lw_set_error(error, LW_STATUS_INVALID_ARGUMENT, "invalid document layout image or output buffer");
        return LW_STATUS_INVALID_ARGUMENT;
    }
    if (layout->image == NULL) {
        layout->image = (float*)malloc((size_t)(3u * plane) * sizeof(float));
        if (layout->image == NULL) {
            lw_set_error(error, LW_STATUS_OUT_OF_MEMORY, "unable to allocate layout image");
            return LW_STATUS_OUT_OF_MEMORY;
        }
    }
    layout_resize_axis(xs, width);
    layout_resize_axis(ys, height);
    for (y = 0u; y < 800u; ++y) {
        for (x = 0u; x < 800u; ++x) {
            float rgb[3] = {0};
            uint32_t ky, kx;
            for (ky = 0u; ky < 4u; ++ky) {
                const uint8_t* row = source + (size_t)ys[y].index[ky] * stride;
                float horizontal[3] = {0};
                for (kx = 0u; kx < 4u; ++kx) {
                    const uint8_t* pixel = row + (size_t)xs[x].index[kx] * 3u;
                    for (channel = 0u; channel < 3u; ++channel)
                        horizontal[channel] += xs[x].weight[kx] * pixel[2u-channel];
                }
                for (channel = 0u; channel < 3u; ++channel)
                    rgb[channel] += ys[y].weight[ky] * horizontal[channel];
            }
            for (channel = 0u; channel < 3u; ++channel)
                layout->image[channel * plane + y * 800u + x] =
                    floorf(fminf(255.0f, fmaxf(0.0f, rgb[channel])) + 0.5f) * (1.0f / 255.0f);
        }
    }
    return LW_STATUS_OK;
}

lw_status lw_document_layout_run_bgr_u8(
    lw_document_layout* layout, const uint8_t* source, uint64_t source_bytes,
    uint32_t width, uint32_t height, uint32_t stride, float* detections,
    uint64_t detection_elements, int32_t* count, int32_t* masks,
    uint64_t mask_elements, lw_error* error) {
    const float shape[2] = {800.0f, 800.0f};
    float scale[2];
    lw_status status;
    if (layout == NULL || layout->version != 3u || detections == NULL || count == NULL ||
        masks == NULL || detection_elements < 300u * 7u || mask_elements < 300u * 200u * 200u) {
        lw_set_error(error, LW_STATUS_INVALID_ARGUMENT, "invalid PP-DocLayoutV3 output buffer");
        return LW_STATUS_INVALID_ARGUMENT;
    }
    status = layout_prepare_bgr(layout, source, source_bytes, width, height, stride, error);
    if (status != LW_STATUS_OK) return status;
    scale[0] = 800.0f / (float)height;
    scale[1] = 800.0f / (float)width;
    return lw_document_layout_run_f32(layout, layout->image, 3u * 800u * 800u, shape, scale,
                                      detections, detection_elements, count, masks, mask_elements, error);
}

lw_status lw_document_layout_v4_run_bgr_u8(
    lw_document_layout* layout, const uint8_t* source, uint64_t source_bytes,
    uint32_t width, uint32_t height, uint32_t stride, lw_document_layout_v4_output* out,
    lw_error* error) {
    const float shape[2] = {800.0f, 800.0f};
    float scale[2];
    lw_status status;
    if (layout == NULL || layout->version != 4u || out == NULL) {
        lw_set_error(error, LW_STATUS_INVALID_ARGUMENT, "invalid PP-DocLayoutV4 output buffer");
        return LW_STATUS_INVALID_ARGUMENT;
    }
    status = layout_prepare_bgr(layout, source, source_bytes, width, height, stride, error);
    if (status != LW_STATUS_OK) return status;
    scale[0] = 800.0f / (float)height;
    scale[1] = 800.0f / (float)width;
    return lw_document_layout_v4_run_f32(layout, layout->image, 3u * 800u * 800u, shape, scale, out, error);
}

static lw_status layout_contour_area(const uint8_t* bitmap, uint32_t side,
                                     uint32_t seed, det_point** scratch,
                                     uint32_t* capacity, double* twice_area) {
    uint32_t count, i;
    double sum = 0.0;
    lw_status status = lw_db_trace_contour(bitmap, side, side, seed,
                                          *scratch, *capacity, &count);
    if (*scratch == NULL || status == LW_STATUS_OUT_OF_BOUNDS) {
        det_point* resized;
        if (status != LW_STATUS_OK && status != LW_STATUS_OUT_OF_BOUNDS) return status;
        resized = (det_point*)realloc(*scratch, (size_t)count * sizeof(*resized));
        if (resized == NULL) return LW_STATUS_OUT_OF_MEMORY;
        *scratch = resized;
        *capacity = count;
        status = lw_db_trace_contour(bitmap, side, side, seed, resized, count, &count);
    }
    if (status != LW_STATUS_OK) return status;
    for (i = 0u; i < count; ++i) {
        const det_point a = (*scratch)[i];
        const det_point b = (*scratch)[(i + 1u) % count];
        sum += (double)a.x * b.y - (double)a.y * b.x;
    }
    *twice_area = fabs(sum);
    return LW_STATUS_OK;
}

lw_status lw_document_layout_mask_polygon(const int32_t* mask, uint64_t mask_elements,
                                          uint32_t width, uint32_t height, const float box[4],
                                          lw_polygon_point* points, uint32_t capacity,
                                          uint32_t* count) {
    enum { side = 200, area = side * side };
    uint8_t* bitmap;
    uint32_t* queue;
    uint32_t bounds[4], axis, x, y, seed = 0u, largest = 0u;
    float clipped[4];
    double largest_area = -1.0;
    det_point* contour = NULL;
    uint32_t contour_capacity = 0u;
    det_point edges[400], hull[800], quad[4];
    uint32_t edge_count = 0u;
    lw_status status = LW_STATUS_OK;
    if (count == NULL) return LW_STATUS_INVALID_ARGUMENT;
    *count = 0u;
    if (mask == NULL || mask_elements < area || box == NULL || width == 0u || height == 0u ||
        (points == NULL && capacity != 0u)) return LW_STATUS_INVALID_ARGUMENT;
    for (axis = 0u; axis < 4u; ++axis) {
        double extent = axis % 2u == 0u ? width : height;
        if (!isfinite(box[axis])) return LW_STATUS_INVALID_ARGUMENT;
        clipped[axis] = (float)fmin(extent, fmax(0.0, box[axis]));
        bounds[axis] = (uint32_t)nearbyint((double)clipped[axis] * side / extent);
    }
    if (clipped[2] <= clipped[0] || clipped[3] <= clipped[1]) return LW_STATUS_INVALID_ARGUMENT;

    bitmap = (uint8_t*)calloc(area, 1u);
    queue = (uint32_t*)malloc(area * sizeof(*queue));
    if (bitmap == NULL || queue == NULL) {
        free(queue);
        free(bitmap);
        return LW_STATUS_OUT_OF_MEMORY;
    }
    for (y = bounds[1]; y < bounds[3]; ++y)
        for (x = bounds[0]; x < bounds[2]; ++x)
            bitmap[y * side + x] = (uint8_t)(mask[y * side + x] != 0);
    for (axis = 0u; axis < area; ++axis) {
        uint32_t head = 0u, end = 0u;
        double contour_area;

        if (bitmap[axis] != 1u) continue;
        bitmap[axis] = 2u;
        queue[end++] = axis;
        while (head < end) {
            uint32_t at = queue[head++];
            int32_t dx, dy;
            for (dy = -1; dy <= 1; ++dy)
                for (dx = -1; dx <= 1; ++dx) {
                    int32_t nx = (int32_t)(at % side) + dx;
                    int32_t ny = (int32_t)(at / side) + dy;
                    uint32_t index;
                    if (nx < 0 || ny < 0 || nx >= side || ny >= side) continue;
                    index = (uint32_t)ny * side + (uint32_t)nx;
                    if (bitmap[index] != 1u) continue;
                    bitmap[index] = 2u;
                    queue[end++] = index;
                }
        }
        status = layout_contour_area(bitmap, side, axis, &contour,
                                     &contour_capacity, &contour_area);
        if (status != LW_STATUS_OK) {
            free(contour);
            free(queue);
            free(bitmap);
            return status;
        }
        if (contour_area > largest_area ||
            (contour_area == largest_area && end > largest)) {
            uint32_t left[side], right[side] = {0}, i;
            largest_area = contour_area;
            largest = end;
            seed = axis;
            edge_count = 0u;
            for (i = 0u; i < side; ++i) left[i] = side;
            for (i = 0u; i < end; ++i) {
                y = queue[i] / side;
                x = queue[i] % side;
                if (x < left[y]) left[y] = x;
                if (x > right[y]) right[y] = x;
            }
            for (y = 0u; y < side; ++y) {
                if (left[y] == side) continue;
                edges[edge_count++] = (det_point){(float)left[y] * ((float)width / side),
                                                 (float)y * ((float)height / side)};
                if (right[y] != left[y])
                    edges[edge_count++] = (det_point){(float)right[y] * ((float)width / side),
                                                     (float)y * ((float)height / side)};
            }
        }
    }
    free(contour);
    free(queue);
    /* A dominant component filling the projected box can use the source
     * box corners directly, avoiding mask-grid stair steps on rectangles. */
    if (largest != 0u &&
        largest * 100u >= (bounds[2] - bounds[0]) * (bounds[3] - bounds[1]) * 95u)
        largest = 0u;
    if (largest != 0u && edge_count >= 3u) {
        float quad_area;
        /* The fitted rectangle encloses the contour, so the area ratio
         * is its IoU with the external polygon. Pixel occupancy includes
         * holes and counts the width of thin bridges, unlike the outline. */
        double polygon_area = largest_area * width * height / (2.0 * area);
        if (lw_db_fit_minimum_quad(edges, edge_count, hull, quad, &quad_area) &&
            polygon_area >= 0.8 * quad_area) {
            /* Axis-aligned fits lose up to one grid cell at each edge when
             * the mask is cropped and traced at sample centers. */
            float dx = (float)width / side, dy = (float)height / side;
            float left = fminf(quad[0].x, quad[2].x);
            float top = fminf(quad[0].y, quad[2].y);
            float right = fmaxf(quad[0].x, quad[2].x);
            float bottom = fmaxf(quad[0].y, quad[2].y);
            int aligned = (fabsf(quad[0].x - quad[1].x) < 0.001f ||
                           fabsf(quad[0].y - quad[1].y) < 0.001f);
            if (aligned && fabsf(left - clipped[0]) <= 1.5f * dx &&
                fabsf(top - clipped[1]) <= 1.5f * dy &&
                fabsf(right - clipped[2]) <= 1.5f * dx &&
                fabsf(bottom - clipped[3]) <= 1.5f * dy) {
                largest = 0u;
            } else {
                free(bitmap);
                *count = 4u;
                if (points == NULL) return LW_STATUS_OK;
                if (capacity < 4u) return LW_STATUS_OUT_OF_BOUNDS;
                for (axis = 0u; axis < 4u; ++axis) {
                    points[axis].x = fminf((float)width, fmaxf(0.0f, quad[axis].x));
                    points[axis].y = fminf((float)height, fmaxf(0.0f, quad[axis].y));
                }
                return LW_STATUS_OK;
            }
        }
    }
    if (largest != 0u)
        status = lw_db_trace_contour(bitmap, side, side, seed, points, capacity, count);
    free(bitmap);
    if ((status == LW_STATUS_OK || status == LW_STATUS_OUT_OF_BOUNDS) && *count < 3u) {
        *count = 4u;
        if (points == NULL) return LW_STATUS_OK;
        if (capacity < 4u) return LW_STATUS_OUT_OF_BOUNDS;
        for (axis = 0u; axis < 4u; ++axis) {
            points[axis].x = clipped[axis == 1u || axis == 2u ? 2u : 0u];
            points[axis].y = clipped[axis >= 2u ? 3u : 1u];
        }
        return LW_STATUS_OK;
    }
    if (status == LW_STATUS_OK && points != NULL) {
        for (axis = 0u; axis < *count; ++axis) {
            points[axis].x *= (float)width / side;
            points[axis].y *= (float)height / side;
        }
    }
    return status;
}
