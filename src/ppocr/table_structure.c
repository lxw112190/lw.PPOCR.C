#include "lw_infer.h"
#include "error_internal.h"
#include "det_internal.h"
#include "executor_internal.h"
#include "session_internal.h"
#include "lwm_read.h"
#include "model_internal.h"
#include "slanet_decoder.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct lw_table_structure {
    lw_model* encoder;
    lw_session* session;
    lw_slanet_weights weights;
    float* weight_storage;
    float* scratch;
    uint32_t feature_count;
    uint64_t image_elements;
    uint32_t width, height;
    float* image_input;
    lw_det_preprocess_workspace preprocess;
};

void lw_table_structure_free(lw_table_structure* table) {
    if (table == NULL) return;
    lw_session_free(table->session);
    lw_model_free(table->encoder);
    free(table->weight_storage);
    free(table->scratch);
    free(table->image_input);
    lw_det_preprocess_workspace_free(&table->preprocess);
    free(table);
}

static lw_status load_weights(lw_table_structure* table, const uint8_t* bytes, uint64_t size) {
    const uint32_t count = 96u*256u + 256u*256u + 512u + 146u*768u + 768u +
        256u*768u + 768u + 2u*(256u*256u + 256u) + 256u*50u + 50u + 256u*8u + 8u;
    uint32_t i;
    const float* cursor;
    if (bytes == NULL || size != 12u + (uint64_t)count * 4u ||
        memcmp(bytes, "LWSL", 4u) != 0 || lwm_read_u32(bytes + 4u) != 1u ||
        lwm_read_u32(bytes + 8u) != count * 4u)
        return LW_STATUS_INVALID_FORMAT;
    table->weight_storage = (float*)malloc((size_t)count * sizeof(float));
    if (table->weight_storage == NULL) return LW_STATUS_OUT_OF_MEMORY;
    for (i = 0u; i < count; ++i) {
        uint32_t bits = lwm_read_u32(bytes + 12u + (size_t)i * 4u);
        memcpy(&table->weight_storage[i], &bits, sizeof(bits));
        if (!isfinite(table->weight_storage[i])) return LW_STATUS_INVALID_FORMAT;
    }
    cursor = table->weight_storage;
#define TAKE(field, elements) table->weights.field = cursor; cursor += (elements)
    TAKE(feature_weight, 96u*256u);
    TAKE(query_weight, 256u*256u);
    TAKE(query_bias, 256u);
    TAKE(energy_weight, 256u);
    TAKE(input_weight, 146u*768u);
    TAKE(input_bias, 768u);
    TAKE(state_weight, 256u*768u);
    TAKE(state_bias, 768u);
    TAKE(token_hidden_weight, 256u*256u);
    TAKE(token_hidden_bias, 256u);
    TAKE(token_weight, 256u*50u);
    TAKE(token_bias, 50u);
    TAKE(box_hidden_weight, 256u*256u);
    TAKE(box_hidden_bias, 256u);
    TAKE(box_weight, 256u*8u);
    TAKE(box_bias, 8u);
#undef TAKE
    return LW_STATUS_OK;
}

static lw_status table_create(const char* encoder_path, const uint8_t* decoder,
                              uint64_t decoder_size, uint32_t width, uint32_t height,
                              int direct_onnx, lw_table_structure** out, lw_error* error) {
    lw_table_structure* table;
    lw_tensor_desc desc;
    lw_status status;
    uint8_t* embedded_decoder = NULL;
    if (out != NULL) *out = NULL;
    if (out == NULL || width == 0u || height == 0u || width > 2048u || height > 2048u) {
        lw_set_error(error, LW_STATUS_INVALID_ARGUMENT, "invalid table session dimensions or output");
        return LW_STATUS_INVALID_ARGUMENT;
    }
    table = (lw_table_structure*)calloc(1u, sizeof(*table));
    if (table == NULL) {
        lw_set_error(error, LW_STATUS_OUT_OF_MEMORY, "unable to allocate table session");
        return LW_STATUS_OUT_OF_MEMORY;
    }
    if (direct_onnx) {
        status = lw_model_load_slanet(encoder_path, &table->encoder, &embedded_decoder, &decoder_size, error);
        if (status != LW_STATUS_OK) goto fail;
        decoder = embedded_decoder;
    }
    status = load_weights(table, decoder, decoder_size);
    free(embedded_decoder);
    if (status != LW_STATUS_OK) {
        lw_set_error(error, status, "unable to load SLANet_plus decoder weights");
        goto fail;
    }
    if (!direct_onnx) {
        status = lw_model_load(encoder_path, NULL, &table->encoder, error);
        if (status != LW_STATUS_OK) goto fail;
    }
    lw_tensor_desc_init(&desc);
    desc.dtype = LW_DTYPE_F32;
    desc.rank = 4u;
    desc.dimensions[0] = 1;
    desc.dimensions[1] = 3;
    desc.dimensions[2] = (int32_t)height;
    desc.dimensions[3] = (int32_t)width;
    status = lw_session_create_document(table->encoder, &desc, 1u, NULL, &table->session, error);
    if (status != LW_STATUS_OK) goto fail;
    lw_tensor_desc_init(&desc);
    if (lw_session_get_output_desc(table->session, 0u, &desc) != LW_STATUS_OK ||
        desc.dtype != LW_DTYPE_F32 || desc.rank != 3u || desc.dimensions[0] != 1 ||
        desc.dimensions[1] < 1 || desc.dimensions[1] > 4096 || desc.dimensions[2] != 96) {
        status = LW_STATUS_INVALID_SHAPE;
        lw_set_error(error, status, "SLANet_plus encoder output must be [1, sequence, 96]");
        goto fail;
    }
    table->feature_count = (uint32_t)desc.dimensions[1];
    table->width = width;
    table->height = height;
    table->image_elements = (uint64_t)width * height * 3u;
    table->scratch = (float*)malloc((size_t)table->feature_count * 353u * sizeof(float));
    if (table->scratch == NULL) {
        status = LW_STATUS_OUT_OF_MEMORY;
        lw_set_error(error, status, "unable to allocate table features");
        goto fail;
    }
    *out = table;
    return LW_STATUS_OK;
fail:
    lw_table_structure_free(table);
    return status;
}

lw_status lw_table_structure_create(const char* encoder_path, const uint8_t* decoder,
                                    uint64_t decoder_size, uint32_t width, uint32_t height,
                                    lw_table_structure** out, lw_error* error) {
    return table_create(encoder_path, decoder, decoder_size, width, height, 0, out, error);
}

lw_status lw_table_structure_create_onnx(const char* model_path, uint32_t width, uint32_t height,
                                         lw_table_structure** out, lw_error* error) {
    return table_create(model_path, NULL, 0u, width, height, 1, out, error);
}

lw_status lw_table_structure_run_f32(lw_table_structure* table, const float* nchw,
                                     uint64_t elements, float* probabilities, float* boxes,
                                     uint32_t capacity, uint32_t* steps, lw_error* error) {
    lw_status status;
    if (steps != NULL) *steps = 0u;
    if (table == NULL || nchw == NULL || probabilities == NULL || boxes == NULL ||
        steps == NULL || capacity == 0u || elements != table->image_elements) {
        lw_set_error(error, LW_STATUS_INVALID_ARGUMENT, "invalid table input or output buffers");
        return LW_STATUS_INVALID_ARGUMENT;
    }
    status = lw_execute_session_f32(table->session, nchw, elements, table->scratch,
                                   (uint64_t)table->feature_count * 96u, error);
    if (status != LW_STATUS_OK) return status;
    *steps = lw_slanet_decode(&table->weights, table->scratch, table->feature_count,
        table->scratch + (size_t)table->feature_count * 96u,
        table->scratch + (size_t)table->feature_count * 352u, probabilities, boxes, capacity);
    return LW_STATUS_OK;
}

/* Match PaddleX ResizeByLong, including half-to-even ties. */
static uint32_t table_resized_side(uint32_t side, uint32_t longest, uint32_t target) {
    uint64_t scaled = (uint64_t)side * target;
    uint32_t quotient = (uint32_t)(scaled / longest);
    uint64_t twice_remainder = 2u * (scaled % longest);
    if (twice_remainder > longest ||
        (twice_remainder == longest && (quotient & 1u) != 0u)) ++quotient;
    return quotient == 0u ? 1u : quotient;
}

lw_status lw_table_structure_run_bgr_u8(
    lw_table_structure* table, const uint8_t* source, uint64_t source_bytes,
    uint32_t width, uint32_t height, uint32_t stride, float* probabilities, float* boxes,
    uint32_t capacity, uint32_t* steps, lw_error* error) {
    enum { SIDE = 488, PLANE = SIDE * SIDE };
    uint32_t longest, rw, rh, channel, row;
    size_t compact_plane;
    lw_status status;
    if (steps != NULL) *steps = 0u;
    if (table == NULL || table->width != SIDE || table->height != SIDE ||
        source == NULL || width == 0u || height == 0u ||
        (uint64_t)width * 3u > stride ||
        (uint64_t)(height - 1u) * stride + (uint64_t)width * 3u > source_bytes ||
        (uint64_t)(height - 1u) * stride + (uint64_t)width * 3u > SIZE_MAX) {
        lw_set_error(error, LW_STATUS_INVALID_ARGUMENT, "BGR table input requires a 488 x 488 session and valid image");
        return LW_STATUS_INVALID_ARGUMENT;
    }
    if (table->image_input == NULL) {
        table->image_input = (float*)malloc(3u * PLANE * sizeof(float));
        if (table->image_input == NULL) {
            lw_set_error(error, LW_STATUS_OUT_OF_MEMORY, "unable to allocate table image");
            return LW_STATUS_OUT_OF_MEMORY;
        }
    }
    longest = width > height ? width : height;
    rw = table_resized_side(width, longest, SIDE);
    rh = table_resized_side(height, longest, SIDE);
    compact_plane = (size_t)rw * rh;
    status = lw_det_preprocess_bgr_u8_fixed(source, source_bytes, width, height, stride, rw, rh,
        table->image_input, 3u * compact_plane, &table->preprocess, NULL, 1u);
    if (status != LW_STATUS_OK) {
        lw_set_error(error, status, "unable to preprocess BGR table image");
        return status;
    }
    /* Expand the normalized planes in reverse order before padding with zeros. */
    for (channel = 3u; channel-- > 0u;) {
        float* plane = table->image_input + (size_t)channel * PLANE;
        const float* compact = table->image_input + (size_t)channel * compact_plane;
        for (row = rh; row-- > 0u;) {
            float* target = plane + (size_t)row * SIDE;
            memmove(target, compact + (size_t)row * rw, (size_t)rw * sizeof(float));
            memset(target + rw, 0, (SIDE - rw) * sizeof(float));
        }
        memset(plane + (size_t)rh * SIDE, 0, (PLANE - (size_t)rh * SIDE) * sizeof(float));
    }
    status = lw_table_structure_run_f32(table, table->image_input, 3u * PLANE, probabilities,
                                        boxes, capacity, steps, error);
    if (status == LW_STATUS_OK) {
        uint32_t i;
        for (i = 0u; i < *steps * 8u; ++i) boxes[i] *= (float)longest;
    }
    return status;
}

/* SLANet_plus uses the upstream table vocabulary after moving ordinary td
 * to the merged token at slot 48 and reserving slots 0 and 49. */
static const char* table_tag(uint32_t id, char attribute[16]) {
    static const char* const tags[] = {
        "", "<thead>", "</thead>", "<tbody>", "</tbody>", "<tr>", "</tr>",
        "<td", ">", "</td>"
    };
    if (id < 10u) return tags[id];
    if (id == 48u) return "<td></td>";
    if (id >= 49u) return "";
    (void)snprintf(attribute, 16u, " %s=\"%u\"", id < 29u ? "colspan" : "rowspan",
                   (unsigned)(uint8_t)(id < 29u ? id - 8u : id - 27u));
    return attribute;
}

static uint32_t best_token(const float* row) {
    uint32_t best = 0u, i;
    for (i = 1u; i < 50u; ++i)
        if (row[i] > row[best]) best = i;
    return best;
}

typedef struct table_bounds { float left, top, right, bottom; } table_bounds;

static table_bounds quad_bounds(const float* p) {
    table_bounds r = {p[0], p[1], p[0], p[1]};
    uint32_t i;
    for (i = 2u; i < 8u; i += 2u) {
        r.left = fminf(r.left, p[i]);
        r.right = fmaxf(r.right, p[i]);
        r.top = fminf(r.top, p[i + 1u]);
        r.bottom = fmaxf(r.bottom, p[i + 1u]);
    }
    return r;
}

static double intersection(table_bounds a, table_bounds b) {
    double width = (double)fminf(a.right, b.right) - fmaxf(a.left, b.left);
    double height = (double)fminf(a.bottom, b.bottom) - fmaxf(a.top, b.top);
    return width > 0.0 && height > 0.0 ? width * height : 0.0;
}

static double bounds_area(table_bounds bounds) {
    return ((double)bounds.right - bounds.left) * ((double)bounds.bottom - bounds.top);
}

static double bounds_distance(table_bounds a, table_bounds b) {
    double start = fabs((double)a.left - b.left) + fabs((double)a.top - b.top);
    double end = fabs((double)a.right - b.right) + fabs((double)a.bottom - b.bottom);
    return start + end + fmin(start, end);
}

/* Match ranking follows SimdPaddleOCR TableStructurePostprocess.cs at c24efb0. */
lw_status lw_table_structure_match_lines(const float* probabilities, const float* boxes,
                                         uint32_t steps, const lw_ocr_line* lines,
                                         uint32_t line_count, uint32_t* cell_steps) {
    table_bounds cells[501];
    uint32_t indices[501];
    uint32_t count = 0u, i;
    if (probabilities == NULL || boxes == NULL || steps > 501u ||
        (line_count != 0u && (lines == NULL || cell_steps == NULL)))
        return LW_STATUS_INVALID_ARGUMENT;
    for (i = 0u; i < steps; ++i) {
        uint32_t token = best_token(probabilities + (size_t)i * 50u);
        if (token == 49u) break;
        if (token == 7u || token == 48u) {
            indices[count] = i;
            cells[count++] = quad_bounds(boxes + (size_t)i * 8u);
        }
    }
    for (i = 0u; i < line_count; ++i) {
        const lw_detection_box* b = &lines[i].box;
        const float points[8] = {b->x1, b->y1, b->x2, b->y2, b->x3, b->y3, b->x4, b->y4};
        table_bounds line = quad_bounds(points);
        double best = -1.0, best_distance = 0.0;
        uint32_t j;
        cell_steps[i] = UINT32_MAX;
        for (j = 0u; j < count; ++j) {
            double overlap = intersection(line, cells[j]);
            double union_area = bounds_area(line) + bounds_area(cells[j]) - overlap;
            double iou = overlap > 0.0 ? overlap / union_area : 0.0;
            double distance = bounds_distance(line, cells[j]);
            if (iou > best || (iou == best && distance < best_distance)) {
                best = iou;
                best_distance = distance;
                cell_steps[i] = indices[j];
            }
        }
    }
    return LW_STATUS_OK;
}

static void html_append(char* html, uint32_t capacity, uint64_t* length, const char* s) {
    size_t bytes = strlen(s);
    if (*length > UINT32_MAX) return;
    if (html != NULL && *length + bytes <= capacity)
        memcpy(html + (size_t)*length, s, bytes);
    *length += bytes;
}

static void html_cell(char* html, uint32_t capacity, uint64_t* length, uint32_t step,
                      const lw_ocr_line* lines, const uint32_t* assignment, uint32_t count,
                      const char* text) {
    uint32_t i;
    int have_line = 0;
    for (i = 0u; i < count; ++i) {
        uint64_t j;
        if (assignment[i] != step || lines[i].text_length == 0u) continue;
        if (have_line) html_append(html, capacity, length, "<br>");
        have_line = 1;
        for (j = 0u; j < lines[i].text_length && *length <= UINT32_MAX; ++j) {
            char byte[2] = {text[lines[i].text_offset + j], '\0'};
            const char* escaped = byte;
            switch (byte[0]) {
            case '&': escaped = "&amp;"; break;
            case '<': escaped = "&lt;"; break;
            case '>': escaped = "&gt;"; break;
            case '"': escaped = "&quot;"; break;
            case '\'': escaped = "&#39;"; break;
            }
            html_append(html, capacity, length, escaped);
        }
    }
}

lw_status lw_table_structure_format_html_with_text(
    const float* probabilities, uint32_t steps, const lw_ocr_line* lines,
    const uint32_t* assignment, uint32_t count, const char* text, uint64_t text_bytes,
    char* html, uint32_t capacity, uint32_t* required) {
    uint64_t length = 0u;
    uint32_t step, cell = UINT32_MAX;
    if (required == NULL) return LW_STATUS_INVALID_ARGUMENT;
    *required = 0u;
    if (probabilities == NULL || steps > 501u || (html == NULL && capacity != 0u) ||
        text_bytes > SIZE_MAX || (count != 0u && (lines == NULL || assignment == NULL || text == NULL)))
        return LW_STATUS_INVALID_ARGUMENT;
    for (step = 0u; step < count; ++step) {
        uint64_t offset = lines[step].text_offset, bytes = lines[step].text_length;
        if (assignment[step] == UINT32_MAX) continue;
        if (assignment[step] >= steps || offset > text_bytes || bytes > text_bytes - offset ||
            memchr(text + (size_t)offset, '\0', (size_t)bytes) != NULL)
            return LW_STATUS_INVALID_ARGUMENT;
    }
    html_append(html, capacity, &length, "<table>");
    for (step = 0u; step < steps; ++step) {
        const float* row = probabilities + (size_t)step * 50u;
        uint32_t id = best_token(row);
        char attribute[16];
        if (id == 49u) break;
        if (id == 48u) {
            html_append(html, capacity, &length, "<td>");
            html_cell(html, capacity, &length, step, lines, assignment, count, text);
            html_append(html, capacity, &length, "</td>");
        } else {
            html_append(html, capacity, &length, table_tag(id, attribute));
            if (id == 7u) cell = step;
            else if (id == 8u && cell != UINT32_MAX) {
                html_cell(html, capacity, &length, cell, lines, assignment, count, text);
                cell = UINT32_MAX;
            } else if (id == 9u) cell = UINT32_MAX;
        }
    }
    html_append(html, capacity, &length, "</table>");
    ++length;
    if (length <= UINT32_MAX) *required = (uint32_t)length;
    if (length > UINT32_MAX || (html != NULL && capacity < length)) {
        if (html != NULL && capacity != 0u) html[0] = '\0';
        return LW_STATUS_OUT_OF_BOUNDS;
    }
    if (html != NULL) html[length - 1u] = '\0';
    return LW_STATUS_OK;
}

lw_status lw_table_structure_format_html(const float* probabilities, uint32_t steps,
                                         char* html, uint32_t capacity, uint32_t* required) {
    return lw_table_structure_format_html_with_text(probabilities, steps, NULL, NULL, 0u, NULL,
                                                     0u, html, capacity, required);
}
