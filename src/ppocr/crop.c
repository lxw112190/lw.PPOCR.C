#include "crop_internal.h"
#include "db_geometry_internal.h"

/* Perspective extraction and optional 180-degree rotation of detected lines. */

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct crop_point {
    double x;
    double y;
} crop_point;

static double edge_length(lw_polygon_point a, lw_polygon_point b) {
    return hypot((double)b.x - a.x, (double)b.y - a.y);
}

lw_status lw_crop_resample_edge(const lw_polygon_point* edge, uint32_t count,
                                lw_polygon_point* samples, uint32_t sample_count) {
    double total = 0.0, traveled = 0.0, length;
    uint32_t i, segment = 0u;
    if (edge == NULL || samples == NULL || count < 2u || sample_count < 2u)
        return LW_STATUS_INVALID_ARGUMENT;
    for (i = 0u; i + 1u < count; ++i) total += edge_length(edge[i], edge[i + 1u]);
    if (!isfinite(total) || total <= 0.0) return LW_STATUS_INVALID_SHAPE;
    samples[0] = edge[0];
    length = edge_length(edge[0], edge[1]);
    for (i = 1u; i + 1u < sample_count; ++i) {
        double distance = total * i / (sample_count - 1u);
        double fraction;
        while (segment + 2u < count && distance >= traveled + length) {
            traveled += length;
            ++segment;
            length = edge_length(edge[segment], edge[segment + 1u]);
        }
        fraction = length > 0.0 ? (distance - traveled) / length : 0.0;
        samples[i].x = (float)((1.0 - fraction) * edge[segment].x + fraction * edge[segment + 1u].x);
        samples[i].y = (float)((1.0 - fraction) * edge[segment].y + fraction * edge[segment + 1u].y);
    }
    samples[sample_count - 1u] = edge[count - 1u];
    return LW_STATUS_OK;
}

static double edge_angle(lw_polygon_point a, lw_polygon_point b,
                         lw_polygon_point c, lw_polygon_point d) {
    double dx = (double)b.x - a.x, dy = (double)b.y - a.y;
    double ex = (double)d.x - c.x, ey = (double)d.y - c.y;
    double cosine = (dx * ex + dy * ey) / ((hypot(dx, dy) + 1e-8) * (hypot(ex, ey) + 1e-8));
    return acos(fmin(1.0, fmax(-1.0, cosine)));
}

/* End-edge scoring follows SimdPaddleOCR SealPostprocess.cs at c24efb0. */
lw_status lw_crop_split_seal_edges(const lw_polygon_point* polygon, uint32_t count,
                                    lw_polygon_point* top, lw_polygon_point* bottom,
                                    uint32_t samples) {
    const double pi = 3.14159265358979323846;
    lw_polygon_point* edge;
    double* scores;
    double center_x = 0.0, center_y = 0.0, max_distance = 0.0, best = -1.0;
    double orientation = 0.0;
    uint32_t i, gap, head = 0u, tail = 0u, length;
    lw_status status;
    if (polygon == NULL || top == NULL || bottom == NULL || count < 5u ||
        count > 2048u || samples < 2u) return LW_STATUS_INVALID_ARGUMENT;
    for (i = 0u; i < count; ++i) {
        if (!isfinite(polygon[i].x) || !isfinite(polygon[i].y)) return LW_STATUS_INVALID_SHAPE;
        center_x += polygon[i].x;
        center_y += polygon[i].y;
    }
    center_x /= count;
    center_y /= count;
    for (i = 0u; i < count; ++i)
        max_distance = fmax(max_distance, hypot(polygon[i].x - center_x, polygon[i].y - center_y));
    if (max_distance <= 0.0) return LW_STATUS_INVALID_SHAPE;
    scores = (double*)malloc(count * sizeof(*scores));
    edge = (lw_polygon_point*)malloc(count * sizeof(*edge));
    if (scores == NULL || edge == NULL) {
        status = LW_STATUS_OUT_OF_MEMORY;
        goto cleanup;
    }
    for (i = 0u; i < count; ++i) {
        lw_polygon_point a = polygon[(i + count - 1u) % count], b = polygon[i];
        lw_polygon_point c = polygon[(i + 1u) % count], d = polygon[(i + 2u) % count];
        double distance = fmax(hypot(b.x - center_x, b.y - center_y), hypot(c.x - center_x, c.y - center_y));
        scores[i] = (0.5 * (edge_angle(a,b,b,c) + edge_angle(b,c,c,d)) +
                     0.15 * edge_angle(a,b,c,d)) / pi + 0.35 * distance / max_distance;
    }
    for (i = 0u; i < count; ++i) {
        for (gap = 2u; gap + 2u <= count; ++gap) {
            double offset = 2.0 * (gap - 2u) / (count - 4u) - 1.0;
            uint32_t other = (i + gap) % count;
            double value = scores[i] + 0.3 * scores[other] * exp(-0.5 * offset * offset);
            if (value > best) { best = value; head = i; tail = other; }
        }
    }
    length = (tail + count - head) % count;
    if (length < 2u || count - length < 2u) {
        status = LW_STATUS_INVALID_SHAPE;
        goto cleanup;
    }
    edge[0] = polygon[(head + 1u) % count];
    for (i = 1u; i < length; ++i) edge[i] = polygon[(head + 1u + i) % count];
    status = lw_crop_resample_edge(edge, length, top, samples);
    if (status != LW_STATUS_OK) goto cleanup;
    length = count - length;
    edge[0] = polygon[head];
    for (i = 1u; i < length; ++i) edge[i] = polygon[(head + count - i) % count];
    status = lw_crop_resample_edge(edge, length, bottom, samples);
    if (status != LW_STATUS_OK) goto cleanup;
    /* Orient both curves left to right and put the visually higher one first. */
    if ((double)top[0].x + bottom[0].x > (double)top[samples-1u].x + bottom[samples-1u].x) {
        for (i = 0u; i < samples / 2u; ++i) {
            uint32_t j = samples - 1u - i;
            lw_polygon_point swap = top[i];
            top[i] = top[j]; top[j] = swap;
            swap = bottom[i]; bottom[i] = bottom[j]; bottom[j] = swap;
        }
    }
    for (i = 0u; i < samples; ++i) orientation += (double)top[i].y - bottom[i].y;
    if (orientation > 0.0) {
        for (i = 0u; i < samples; ++i) {
            lw_polygon_point swap = top[i];
            top[i] = bottom[i]; bottom[i] = swap;
        }
    }
cleanup:
    free(edge);
    free(scores);
    return status;
}

static int load_points(const lw_detection_box* box, crop_point points[4]) {
    const float values[8] = {box->x1, box->y1, box->x2, box->y2,
                             box->x3, box->y3, box->x4, box->y4};
    uint32_t index;
    for (index = 0u; index < 4u; ++index) {
        if (!isfinite(values[index * 2u]) || !isfinite(values[index * 2u + 1u]))
            return 0;
        points[index].x = values[index * 2u];
        points[index].y = values[index * 2u + 1u];
    }
    return 1;
}

static double point_distance(crop_point left, crop_point right) {
    return hypot(right.x - left.x, right.y - left.y);
}

typedef struct crop_transform {
    double a, b, c, d, e, f, g, h;
} crop_transform;

static int make_transform(const crop_point points[4], crop_transform* t) {
    double dx1 = points[1].x - points[2].x, dx2 = points[3].x - points[2].x;
    double dx3 = points[0].x - points[1].x + points[2].x - points[3].x;
    double dy1 = points[1].y - points[2].y, dy2 = points[3].y - points[2].y;
    double dy3 = points[0].y - points[1].y + points[2].y - points[3].y;
    t->g = t->h = 0.0;
    if (fabs(dx3) > 1.0e-12 || fabs(dy3) > 1.0e-12) {
        double denominator = dx1 * dy2 - dx2 * dy1;
        if (!isfinite(denominator) || fabs(denominator) <= 1.0e-12) return 0;
        t->g = (dx3 * dy2 - dx2 * dy3) / denominator;
        t->h = (dx1 * dy3 - dx3 * dy1) / denominator;
    }
    t->a = points[1].x - points[0].x + t->g * points[1].x;
    t->b = points[3].x - points[0].x + t->h * points[3].x;
    t->c = points[0].x;
    t->d = points[1].y - points[0].y + t->g * points[1].y;
    t->e = points[3].y - points[0].y + t->h * points[3].y;
    t->f = points[0].y;
    return 1;
}

static int transform_point(const crop_transform* t, double u, double v, double* x, double* y) {
    double denominator = t->g * u + t->h * v + 1.0;
    if (!isfinite(denominator) || fabs(denominator) <= 1.0e-12) return 0;
    *x = (t->a * u + t->b * v + t->c) / denominator;
    *y = (t->d * u + t->e * v + t->f) / denominator;
    return isfinite(*x) && isfinite(*y);
}

lw_status lw_ctc_estimate_character_box(
    const lw_detection_box* box, uint32_t rotation_degrees,
    const lw_ctc_span* span, const lw_ctc_span* previous, const lw_ctc_span* next,
    uint32_t time_steps, uint32_t resized_width, uint32_t tensor_width,
    lw_polygon_point corners[4]) {
    crop_point points[4];
    crop_transform transform;
    double left, right, scale;
    uint32_t i;
    int vertical;
    if (box == NULL || span == NULL || corners == NULL || resized_width == 0u ||
        tensor_width < resized_width || span->start_column >= span->end_column ||
        span->end_column > time_steps || (rotation_degrees != 0u && rotation_degrees != 180u) ||
        (previous != NULL && previous->end_column > span->start_column) ||
        (next != NULL && (next->start_column < span->end_column || next->start_column >= time_steps)))
        return LW_STATUS_INVALID_ARGUMENT;
    if (!load_points(box, points) || !make_transform(points, &transform))
        return LW_STATUS_INVALID_SHAPE;
    vertical = floor(point_distance(points[0], points[3]) + 0.5) >=
               1.5 * floor(point_distance(points[0], points[1]) + 0.5);
    scale = (double)tensor_width / resized_width / time_steps;
    left = scale * (previous == NULL ? span->start_column :
                    ((double)previous->end_column + span->start_column) * 0.5);
    right = scale * (next == NULL ? span->end_column :
                     ((double)next->start_column + span->end_column) * 0.5);
    if (rotation_degrees == 180u) {
        double start = left;
        left = 1.0 - right;
        right = 1.0 - start;
    }
    left = fmax(0.0, fmin(1.0, left));
    right = fmax(0.0, fmin(1.0, right));
    for (i = 0u; i < 4u; ++i) {
        double along = i == 0u || i == 3u ? left : right;
        double cross = i < 2u ? 0.0 : 1.0;
        double x, y;
        if (!transform_point(&transform, vertical ? cross : along, vertical ? 1.0 - along : cross, &x, &y))
            return LW_STATUS_INVALID_SHAPE;
        corners[i].x = (float)x;
        corners[i].y = (float)y;
    }
    return LW_STATUS_OK;
}

lw_status lw_crop_quad_size(const lw_detection_box* box, uint32_t* crop_width,
                            uint32_t* crop_height, uint64_t* crop_byte_count) {
    crop_point points[4];
    double width_value;
    double height_value;
    uint64_t width;
    uint64_t height;
    int rotate_vertical;
    if (crop_width != NULL)
        *crop_width = 0u;
    if (crop_height != NULL)
        *crop_height = 0u;
    if (crop_byte_count != NULL)
        *crop_byte_count = 0u;
    if (box == NULL || crop_width == NULL || crop_height == NULL || crop_byte_count == NULL ||
        !load_points(box, points))
        return LW_STATUS_INVALID_ARGUMENT;
    width_value = point_distance(points[0], points[1]);
    height_value = point_distance(points[0], points[3]);
    if (!isfinite(width_value) || !isfinite(height_value) || width_value < 1.0 ||
        height_value < 1.0 || width_value > UINT32_MAX || height_value > UINT32_MAX)
        return LW_STATUS_INVALID_SHAPE;
    width = (uint64_t)floor(width_value + 0.5);
    height = (uint64_t)floor(height_value + 0.5);
    if (width == 0u)
        width = 1u;
    if (height == 0u)
        height = 1u;
    rotate_vertical = (double)height >= (double)width * 1.5;
    if (width > UINT64_MAX / height || width * height > UINT64_MAX / 3u)
        return LW_STATUS_OUT_OF_BOUNDS;
    *crop_byte_count = width * height * 3u;
    *crop_width = (uint32_t)(rotate_vertical ? height : width);
    *crop_height = (uint32_t)(rotate_vertical ? width : height);
    return LW_STATUS_OK;
}

static uint32_t clamp_coordinate(int64_t value, uint32_t limit) {
    if (value < 0)
        return 0u;
    if ((uint64_t)value >= limit)
        return limit - 1u;
    return (uint32_t)value;
}

static uint8_t sample_channel(const uint8_t* source, uint32_t source_width, uint32_t source_height,
                              uint32_t source_stride, double x, double y, uint32_t channel) {
    int64_t x0_raw = (int64_t)floor(x);
    int64_t y0_raw = (int64_t)floor(y);
    uint32_t x0 = clamp_coordinate(x0_raw, source_width);
    uint32_t x1 = clamp_coordinate(x0_raw + 1, source_width);
    uint32_t y0 = clamp_coordinate(y0_raw, source_height);
    uint32_t y1 = clamp_coordinate(y0_raw + 1, source_height);
    double wx = x - x0_raw;
    double wy = y - y0_raw;
    double top_left = source[(size_t)((uint64_t)y0 * source_stride + (uint64_t)x0 * 3u + channel)];
    double top_right = source[(size_t)((uint64_t)y0 * source_stride + (uint64_t)x1 * 3u + channel)];
    double bottom_left =
        source[(size_t)((uint64_t)y1 * source_stride + (uint64_t)x0 * 3u + channel)];
    double bottom_right =
        source[(size_t)((uint64_t)y1 * source_stride + (uint64_t)x1 * 3u + channel)];
    double top = top_left + (top_right - top_left) * wx;
    double bottom = bottom_left + (bottom_right - bottom_left) * wx;
    double value = top + (bottom - top) * wy;
    if (value <= 0.0)
        return 0u;
    if (value >= 255.0)
        return 255u;
    return (uint8_t)floor(value + 0.5);
}

lw_status lw_crop_quad_bgr_u8_band(const uint8_t* source, uint64_t source_byte_count,
                                   uint32_t source_width, uint32_t source_height,
                                   uint32_t source_stride, const lw_detection_box* box,
                                   uint8_t* crop, uint64_t crop_capacity,
                                   uint32_t* crop_width, uint32_t* crop_height,
                                   uint64_t* crop_byte_count, uint32_t row_begin,
                                   uint32_t row_end);

lw_status lw_crop_strip_bgr_u8(const uint8_t* source, uint64_t source_bytes,
                               uint32_t width, uint32_t height, uint32_t stride,
                               const lw_polygon_point* top, const lw_polygon_point* bottom,
                               uint32_t points, uint8_t* target, uint64_t capacity,
                               uint32_t* crop_width, uint32_t* crop_height)
{
    uint32_t i, x, y;
    double length = 0.0, thickness = 0.0;
    uint64_t source_minimum, pixels;
    if (source == NULL || top == NULL || bottom == NULL || points < 2u ||
        width == 0u || height == 0u || stride < (uint64_t)width * 3u ||
        crop_width == NULL || crop_height == NULL) return LW_STATUS_INVALID_ARGUMENT;
    source_minimum = (uint64_t)(height - 1u) * stride + (uint64_t)width * 3u;
    if (source_minimum > source_bytes || source_minimum > SIZE_MAX) return LW_STATUS_OUT_OF_BOUNDS;
    for (i = 0u; i < points; ++i) {
        if (!isfinite(top[i].x) || !isfinite(top[i].y) ||
            !isfinite(bottom[i].x) || !isfinite(bottom[i].y) ||
            top[i].x < 0.0 || bottom[i].x < 0.0 || top[i].x > (double)width || bottom[i].x > (double)width ||
            top[i].y < 0.0 || bottom[i].y < 0.0 || top[i].y > (double)height || bottom[i].y > (double)height)
            return LW_STATUS_INVALID_SHAPE;
        thickness += edge_length(top[i], bottom[i]);
        if (i != 0u) length += (edge_length(top[i - 1u], top[i]) + edge_length(bottom[i - 1u], bottom[i])) * 0.5;
    }
    length = floor(length + 0.5);
    thickness = floor(thickness / points + 0.5);
    if (length < 2.0 || thickness < 2.0 || length > UINT32_MAX || thickness > UINT32_MAX)
        return LW_STATUS_INVALID_SHAPE;
    *crop_width = (uint32_t)length;
    *crop_height = (uint32_t)thickness;
    pixels = (uint64_t)*crop_width * *crop_height;
    if (pixels > SIZE_MAX / 3u) return LW_STATUS_OUT_OF_BOUNDS;
    if (target == NULL) return capacity == 0u ? LW_STATUS_OK : LW_STATUS_INVALID_ARGUMENT;
    if (capacity < pixels * 3u) return LW_STATUS_OUT_OF_BOUNDS;
    for (x = 0u; x < *crop_width; ++x) {
        double u = ((double)x + 0.5) * (points - 1u) / *crop_width;
        uint32_t segment = (uint32_t)fmin(u, points - 2u);
        double f = u - segment;
        double tx = top[segment].x + f * ((double)top[segment+1u].x - top[segment].x);
        double ty = top[segment].y + f * ((double)top[segment+1u].y - top[segment].y);
        double bx = bottom[segment].x + f * ((double)bottom[segment+1u].x - bottom[segment].x);
        double by = bottom[segment].y + f * ((double)bottom[segment+1u].y - bottom[segment].y);
        for (y = 0u; y < *crop_height; ++y) {
            double v = ((double)y + 0.5) / *crop_height;
            uint32_t channel;
            for (channel = 0u; channel < 3u; ++channel)
                target[((size_t)y * *crop_width + x) * 3u + channel] =
                    sample_channel(source, width, height, stride, tx + v * (bx - tx), ty + v * (by - ty), channel);
        }
    }
    return LW_STATUS_OK;
}

uint32_t lw_crop_quad_unrotated_height(const lw_detection_box* box) {
    crop_point points[4];
    if (box == NULL || !load_points(box, points)) return 0u;
    return (uint32_t)floor(point_distance(points[0], points[3]) + 0.5);
}

lw_status lw_crop_quad_bgr_u8_band(const uint8_t* source, uint64_t source_byte_count,
                                   uint32_t source_width, uint32_t source_height,
                                   uint32_t source_stride, const lw_detection_box* box,
                                   uint8_t* crop, uint64_t crop_capacity,
                                   uint32_t* crop_width, uint32_t* crop_height,
                                   uint64_t* crop_byte_count, uint32_t row_begin,
                                   uint32_t row_end) {
    crop_point points[4];
    uint32_t output_width;
    uint32_t output_height;
    uint64_t required_bytes;
    uint32_t unrotated_width;
    uint32_t unrotated_height;
    int rotate_vertical;
    crop_transform transform;
    uint64_t row_bytes;
    uint64_t required_source_bytes;
    uint32_t y;
    lw_status status;
    if (crop_width == NULL || crop_height == NULL || crop_byte_count == NULL)
        return LW_STATUS_INVALID_ARGUMENT;
    status = lw_crop_quad_size(box, &output_width, &output_height, &required_bytes);
    if (status != LW_STATUS_OK)
        return status;
    if (source == NULL || crop == NULL || source_width == 0u || source_height == 0u ||
        !load_points(box, points))
        return LW_STATUS_INVALID_ARGUMENT;
    row_bytes = (uint64_t)source_width * 3u;
    if (row_bytes > UINT32_MAX || source_stride < row_bytes ||
        (uint64_t)(source_height - 1u) * source_stride > UINT64_MAX - row_bytes)
        return LW_STATUS_INVALID_SHAPE;
    required_source_bytes = (uint64_t)(source_height - 1u) * source_stride + row_bytes;
    if (source_byte_count < required_source_bytes || required_source_bytes > SIZE_MAX)
        return LW_STATUS_INVALID_SHAPE;
    if (crop_capacity < required_bytes || required_bytes > SIZE_MAX)
        return LW_STATUS_OUT_OF_BOUNDS;
    unrotated_width = (uint32_t)floor(point_distance(points[0], points[1]) + 0.5);
    unrotated_height = (uint32_t)floor(point_distance(points[0], points[3]) + 0.5);
    if (row_begin >= row_end || row_end > unrotated_height)
        return LW_STATUS_INVALID_ARGUMENT;
    rotate_vertical = (double)unrotated_height >= (double)unrotated_width * 1.5;

    if (!make_transform(points, &transform)) return LW_STATUS_INVALID_SHAPE;
    /* Sample backwards from destination to source. Backward mapping avoids
     * holes, while bilinear sampling gives smoother character edges. Bands
     * are row-disjoint output ranges with identical per-pixel math, so the
     * parallel phase writes bit-identical crops. */
    for (y = row_begin; y < row_end; ++y) {
        uint32_t x;
        double v = (double)y / unrotated_height;
        for (x = 0u; x < unrotated_width; ++x) {
            double u = (double)x / unrotated_width;
            double source_x;
            double source_y;
            /* Very tall regions are rotated into the horizontal orientation
             * expected by PP-OCR REC before optional CLS correction. */
            uint32_t destination_x = rotate_vertical ? unrotated_height - 1u - y : x;
            uint32_t destination_y = rotate_vertical ? x : y;
            uint64_t destination = ((uint64_t)destination_y * output_width + destination_x) * 3u;
            uint32_t channel;
            if (!transform_point(&transform, u, v, &source_x, &source_y))
                return LW_STATUS_INVALID_SHAPE;
            for (channel = 0u; channel < 3u; ++channel) {
                crop[(size_t)(destination + channel)] =
                    sample_channel(source, source_width, source_height, source_stride, source_x,
                                   source_y, channel);
            }
        }
    }
    *crop_width = output_width;
    *crop_height = output_height;
    *crop_byte_count = required_bytes;
    return LW_STATUS_OK;
}

lw_status lw_crop_quad_bgr_u8(const uint8_t* source, uint64_t source_byte_count,
                              uint32_t source_width, uint32_t source_height, uint32_t source_stride,
                              const lw_detection_box* box, uint8_t* crop, uint64_t crop_capacity,
                              uint32_t* crop_width, uint32_t* crop_height,
                              uint64_t* crop_byte_count) {
    uint32_t unrotated_height = lw_crop_quad_unrotated_height(box);
    return lw_crop_quad_bgr_u8_band(source, source_byte_count, source_width, source_height,
                                    source_stride, box, crop, crop_capacity, crop_width,
                                    crop_height, crop_byte_count, 0u, unrotated_height);
}

void lw_rotate_bgr_u8_180(uint8_t* pixels, uint32_t width, uint32_t height) {
    uint64_t pixel_count;
    uint64_t left;
    if (pixels == NULL)
        return;
    pixel_count = (uint64_t)width * height;
    for (left = 0u; left < pixel_count / 2u; ++left) {
        uint64_t right = pixel_count - 1u - left;
        uint32_t channel;
        for (channel = 0u; channel < 3u; ++channel) {
            uint8_t value = pixels[(size_t)(left * 3u + channel)];
            pixels[(size_t)(left * 3u + channel)] = pixels[(size_t)(right * 3u + channel)];
            pixels[(size_t)(right * 3u + channel)] = value;
        }
    }
}

static lw_status seal_rectify(
    const uint8_t* source, uint64_t source_bytes, uint32_t width, uint32_t height, uint32_t stride,
    const lw_polygon_point* polygon, uint32_t point_count, uint8_t* crop, uint64_t crop_capacity,
    uint32_t* crop_width, uint32_t* crop_height, uint64_t* crop_bytes, int curved)
{
    enum { sample_count = 16, max_points = 2048 };
    lw_polygon_point *scratch, quad[4], top[sample_count], bottom[sample_count];
    uint32_t i;
    float rectangle_area;
    double signed_area = 0.0;
    lw_detection_box box = {0};
    lw_status status;
    if (source == NULL || polygon == NULL || point_count < 3u || point_count > max_points ||
        crop_width == NULL || crop_height == NULL || crop_bytes == NULL ||
        width == 0u || height == 0u || stride < (uint64_t)width * 3u ||
        (crop == NULL && crop_capacity != 0u)) return LW_STATUS_INVALID_ARGUMENT;
    *crop_width = 0u;
    *crop_height = 0u;
    *crop_bytes = 0u;
    if ((uint64_t)(height - 1u) * stride + (uint64_t)width * 3u > source_bytes ||
        (uint64_t)(height - 1u) * stride + (uint64_t)width * 3u > SIZE_MAX)
        return LW_STATUS_OUT_OF_BOUNDS;
    for (i = 0u; i < point_count; ++i) {
        lw_polygon_point a = polygon[i], b = polygon[(i + 1u) % point_count];
        if (!isfinite(a.x) || !isfinite(a.y) || a.x < 0.0f || a.y < 0.0f ||
            a.x > (double)width || a.y > (double)height) return LW_STATUS_INVALID_SHAPE;
        signed_area += (double)a.x * b.y - (double)a.y * b.x;
    }
    scratch = (lw_polygon_point*)malloc(3u * point_count * sizeof(*scratch));
    if (scratch == NULL) return LW_STATUS_OUT_OF_MEMORY;
    memcpy(scratch, polygon, point_count * sizeof(*scratch));
    i = (uint32_t)lw_db_fit_minimum_quad(scratch, point_count, scratch + point_count, quad, &rectangle_area);
    free(scratch);
    if (!i) return LW_STATUS_INVALID_SHAPE;
    if (curved && point_count >= 5u && fabs(signed_area) * 0.5 < 0.7 * rectangle_area) {
        status = lw_crop_split_seal_edges(polygon, point_count, top, bottom, sample_count);
        if (status == LW_STATUS_OUT_OF_MEMORY) return status;
        if (status == LW_STATUS_OK) {
            status = lw_crop_strip_bgr_u8(source, source_bytes, width, height, stride,
                                          top, bottom, sample_count, crop, crop_capacity,
                                          crop_width, crop_height);
            if (status != LW_STATUS_INVALID_SHAPE) {
                if (*crop_height != 0u && (uint64_t)*crop_width * *crop_height <= UINT64_MAX / 3u)
                    *crop_bytes = (uint64_t)*crop_width * *crop_height * 3u;
                return status;
            }
        }
    }
    box.x1 = quad[0].x; box.y1 = quad[0].y;
    box.x2 = quad[1].x; box.y2 = quad[1].y;
    box.x3 = quad[2].x; box.y3 = quad[2].y;
    box.x4 = quad[3].x; box.y4 = quad[3].y;
    if (crop == NULL) return lw_crop_quad_size(&box, crop_width, crop_height, crop_bytes);
    return lw_crop_quad_bgr_u8(source, source_bytes, width, height, stride, &box,
                              crop, crop_capacity, crop_width, crop_height, crop_bytes);
}

lw_status lw_seal_rectify_bgr_u8(
    const uint8_t* source, uint64_t source_bytes, uint32_t width, uint32_t height, uint32_t stride,
    const lw_polygon_point* polygon, uint32_t point_count, uint8_t* crop, uint64_t crop_capacity,
    uint32_t* crop_width, uint32_t* crop_height, uint64_t* crop_bytes)
{
    return seal_rectify(source, source_bytes, width, height, stride, polygon, point_count,
                        crop, crop_capacity, crop_width, crop_height, crop_bytes, 1);
}

lw_status lw_seal_rectify_rectangle_bgr_u8(
    const uint8_t* source, uint64_t source_bytes, uint32_t width, uint32_t height, uint32_t stride,
    const lw_polygon_point* polygon, uint32_t point_count, uint8_t* crop, uint64_t crop_capacity,
    uint32_t* crop_width, uint32_t* crop_height, uint64_t* crop_bytes)
{
    return seal_rectify(source, source_bytes, width, height, stride, polygon, point_count,
                        crop, crop_capacity, crop_width, crop_height, crop_bytes, 0);
}
