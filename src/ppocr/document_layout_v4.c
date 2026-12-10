/* PP-DocLayoutV4 region processing and rectification follow PaddleX's defaults.
 * Reference: SimdPaddleOCR v3.0.0, LayoutPostprocessV4 and PaddleOcrLayoutRectifier
 * (Apache-2.0). */
#include "lw_infer.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define QUERIES LW_DOCUMENT_LAYOUT_V4_QUERIES
#define RADIANS 0.01745329251994329577

typedef struct layout_point { double x, y; } layout_point;
typedef struct layout_candidate {
    lw_layout_v4_region region;
    uint32_t query;
    double area;
} layout_candidate;

static double round_even(double value) {
    double base = floor(value), fraction = value - base;
    return base + (fraction > 0.5 || (fraction == 0.5 && fmod(base, 2.0) != 0.0));
}

static double cross(layout_point a, layout_point b, layout_point p) {
    return (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x);
}

static double polygon_area(const layout_point* points, uint32_t count) {
    double twice = 0.0;
    uint32_t i;
    for (i = 1u; i + 1u < count; ++i) twice += cross(points[0], points[i], points[i + 1u]);
    return twice * 0.5;
}

static void read_corners(const lw_layout_v4_region* region, layout_point corners[4]) {
    uint32_t i;
    for (i = 0u; i < 4u; ++i)
        corners[i] = (layout_point){region->corners[i].x, region->corners[i].y};
}

static double quad_overlap(const layout_candidate* a, const layout_candidate* b) {
    layout_point buffer[2][12], clip[4];
    uint32_t side, i, count = 4u, bank = 0u;
    double sign, minimum = fmin(a->area, b->area);
    if (minimum <= 0.0 || a->region.bounds[2] <= b->region.bounds[0] ||
        b->region.bounds[2] <= a->region.bounds[0] || a->region.bounds[3] <= b->region.bounds[1] ||
        b->region.bounds[3] <= a->region.bounds[1]) return 0.0;
    read_corners(&a->region, buffer[0]);
    read_corners(&b->region, clip);
    sign = polygon_area(clip, 4u) < 0.0 ? -1.0 : 1.0;
    for (side = 0u; side < 4u && count != 0u; ++side) {
        layout_point p = clip[side], q = clip[(side + 1u) % 4u];
        layout_point* src = buffer[bank];
        layout_point* dst = buffer[1u - bank];
        layout_point previous = src[count - 1u];
        double d_previous = sign * cross(p, q, previous);
        uint32_t written = 0u;
        for (i = 0u; i < count; ++i) {
            layout_point current = src[i];
            double d = sign * cross(p, q, current);
            if ((d >= 0.0) != (d_previous >= 0.0)) {
                double t = d_previous / (d_previous - d);
                if (written == 12u) return 0.0;
                dst[written++] = (layout_point){previous.x + t * (current.x - previous.x),
                                               previous.y + t * (current.y - previous.y)};
            }
            if (d >= 0.0) {
                if (written == 12u) return 0.0;
                dst[written++] = current;
            }
            previous = current;
            d_previous = d;
        }
        bank = 1u - bank;
        count = written;
    }
    return fabs(polygon_area(buffer[bank], count)) / minimum;
}

static uint32_t find_root(uint32_t parent[QUERIES], uint32_t node) {
    while (parent[node] != node) {
        parent[node] = parent[parent[node]];
        node = parent[node];
    }
    return node;
}

/* The first DFS back edge determines the cycle. Remove its weakest successor
 * edge and restart, preserving query-index tie order. */
static int remove_cycle(uint32_t n, uint8_t* edges, const float* scores, uint32_t node,
                        uint8_t state[QUERIES], uint32_t path[QUERIES], uint32_t depth) {
    uint32_t next;
    state[node] = 1u;
    path[depth] = node;
    for (next = 0u; next < n; ++next) {
        if (edges[node * n + next] == 0u) continue;
        if (state[next] == 0u) {
            if (remove_cycle(n, edges, scores, next, state, path, depth + 1u)) return 1;
        } else if (state[next] == 1u) {
            uint32_t i = depth, weakest = node * n + next;
            while (path[i] != next) --i;
            for (; i < depth; ++i) {
                uint32_t edge = path[i] * n + path[i + 1u];
                if (scores[edge] < scores[weakest] ||
                    (scores[edge] == scores[weakest] && weakest == node * n + next)) weakest = edge;
            }
            edges[weakest] = 0u;
            return 1;
        }
    }
    state[node] = 2u;
    return 0;
}

static float layout_sigmoid(float value) {
    float e = expf(-fabsf(value));
    return value >= 0.0f ? 1.0f / (1.0f + e) : e / (1.0f + e);
}

static lw_status decode_order(const lw_document_layout_v4_output* output,
                              const layout_candidate* candidates, uint32_t count,
                              uint32_t order[QUERIES]) {
    uint8_t selected[QUERIES] = {0}, emitted[QUERIES] = {0}, used[QUERIES] = {0};
    uint32_t query[QUERIES], parent[QUERIES], degree[QUERIES] = {0}, path[QUERIES];
    uint32_t component[QUERIES], roots[QUERIES], sizes[QUERIES] = {0};
    float votes[QUERIES] = {0}, means[QUERIES] = {0};
    uint32_t n = 0u, num_components = 0u, rank = 0u, i, j, k;
    uint8_t* edges;
    float* weights;
    if (count < 2u) return LW_STATUS_OK;
    for (i = 0u; i < count; ++i) selected[candidates[i].query] = 1u;
    for (i = 0u; i < QUERIES; ++i) if (selected[i] != 0u) query[n++] = i;
    if (n < 2u) return LW_STATUS_OK;
    edges = (uint8_t*)calloc((size_t)n * n, sizeof(*edges));
    weights = (float*)malloc((size_t)n * n * sizeof(*weights));
    if (edges == NULL || weights == NULL) {
        free(weights);
        free(edges);
        return LW_STATUS_OUT_OF_MEMORY;
    }
    for (i = 0u; i < n; ++i) {
        parent[i] = i;
        for (j = 0u; j < n; ++j) {
            float value = output->successor[query[i]][query[j]];
            weights[i * n + j] = value;
            edges[i * n + j] = (uint8_t)(i != j && value > 0.0f);
        }
    }
    for (;;) {
        uint8_t state[QUERIES] = {0};
        for (i = 0u; i < n; ++i)
            if (state[i] == 0u && remove_cycle(n, edges, weights, i, state, path, 0u)) break;
        if (i == n) break;
    }
    for (i = 0u; i < n; ++i) {
        for (j = 0u; j < n; ++j) {
            float score = output->precedence[query[i]][query[j]];
            if (isnan(score)) { free(weights); free(edges); return LW_STATUS_INVALID_FORMAT; }
            weights[i * n + j] = i == j ? 0.0f : layout_sigmoid(score);
            votes[j] += weights[i * n + j];
            if (edges[i * n + j] != 0u) {
                uint32_t from_root = find_root(parent, i);
                uint32_t to_root = find_root(parent, j);
                parent[from_root] = to_root;
                ++degree[j];
            }
        }
    }
    for (i = 0u; i < n; ++i) {
        uint32_t root = find_root(parent, i);
        for (j = 0u; j < num_components && roots[j] != root; ++j) {}
        if (j == num_components) roots[num_components++] = root;
        component[i] = j;
        ++sizes[j];
        means[j] += votes[i];
    }
    for (i = 0u; i < num_components; ++i) means[i] /= (float)sizes[i];
    for (k = 0u; k < num_components; ++k) {
        uint32_t c = num_components, todo;
        for (i = 0u; i < num_components; ++i)
            if (used[i] == 0u && (c == num_components || means[i] < means[c])) c = i;
        used[c] = 1u;
        for (todo = 0u; todo < sizes[c]; ++todo) {
            uint32_t best = n;
            float best_score = -1.0f;
            for (i = 0u; i < n; ++i) {
                float score = 0.0f;
                if (component[i] != c || degree[i] != 0u || emitted[i] != 0u) continue;
                for (j = 0u; j < n; ++j)
                    if (component[j] == c && degree[j] == 0u && emitted[j] == 0u)
                        score += weights[i * n + j];
                if (score > best_score) { best = i; best_score = score; }
            }
            if (best == n) { free(weights); free(edges); return LW_STATUS_INVALID_FORMAT; }
            order[query[best]] = rank++;
            emitted[best] = 1u;
            for (j = 0u; j < n; ++j) degree[j] -= edges[best * n + j];
        }
    }
    free(weights);
    free(edges);
    return LW_STATUS_OK;
}

static int layout_visual(uint32_t cls) {
    return cls == 3u || cls == 14u || cls == 20u || cls == 21u;
}

lw_status lw_document_layout_v4_regions(
    const lw_document_layout_v4_output* output, uint32_t width, uint32_t height, float threshold,
    lw_layout_v4_region* regions, uint32_t capacity, uint32_t* count) {
    static const uint8_t skip_order[25] = {0,0,1,1,0,0,0,1,1,1,1,0,1,1,1,0,0,0,0,0,0,1,0,0,1};
    layout_candidate candidates[QUERIES];
    uint32_t order[QUERIES] = {0}, sorted[QUERIES];
    uint8_t removed[QUERIES] = {0};
    uint32_t used = 0u, i, j, written = 0u, next_order = 1u;
    lw_status status;
    if (count != NULL) *count = 0u;
    if (output == NULL || count == NULL || width == 0u || height == 0u || width > INT32_MAX ||
        height > INT32_MAX || !isfinite(threshold) || threshold < 0.0f || threshold > 1.0f ||
        (regions == NULL && capacity != 0u)) return LW_STATUS_INVALID_ARGUMENT;
    if (output->count < 0 || output->count > (int32_t)QUERIES) return LW_STATUS_INVALID_FORMAT;
    for (i = 0u; i < (uint32_t)output->count; ++i) {
        const float* row = output->detections[i];
        layout_point quad[4];
        double left = width, top = height, right = 0.0, bottom = 0.0;
        layout_candidate* candidate = &candidates[used];
        int64_t query = output->query_indices[i];
        if (!(row[1] > threshold) || row[0] == -1.0f) continue;
        if (!isfinite(row[1]) || row[1] > 1.0f || !isfinite(row[0]) || row[0] < 0.0f ||
            row[0] >= 25.0f || truncf(row[0]) != row[0] || query < 0 || query >= QUERIES)
            return LW_STATUS_INVALID_FORMAT;
        candidate->region.class_id = (uint32_t)row[0];
        candidate->region.reading_order = 0u;
        candidate->region.score = row[1];
        candidate->query = (uint32_t)query;
        for (j = 0u; j < 4u; ++j) {
            float x = row[2u + 2u * j], y = row[3u + 2u * j];
            if (!isfinite(x) || !isfinite(y)) return LW_STATUS_INVALID_FORMAT;
            candidate->region.corners[j] = (lw_polygon_point){x, y};
            quad[j] = (layout_point){x, y};
            left = fmin(left, x); top = fmin(top, y);
            right = fmax(right, x); bottom = fmax(bottom, y);
        }
        candidate->area = fabs(polygon_area(quad, 4u));
        candidate->region.bounds[0] = (int32_t)fmax(0.0, round_even(left));
        candidate->region.bounds[1] = (int32_t)fmax(0.0, round_even(top));
        candidate->region.bounds[2] = (int32_t)fmin(width, round_even(right));
        candidate->region.bounds[3] = (int32_t)fmin(height, round_even(bottom));
        ++used;
    }
    status = decode_order(output, candidates, used, order);
    if (status != LW_STATUS_OK) return status;
    if (used > 1u) {
        double limit = (width > height ? 0.82 : 0.93) * width * height;
        uint32_t retained = 0u;
        for (i = 0u; i < used; ++i) {
            removed[i] = (uint8_t)(candidates[i].region.class_id == 14u && candidates[i].area > limit);
            retained += removed[i] == 0u;
        }
        if (retained == 0u) memset(removed, 0, sizeof(removed));
    }
    for (i = 0u; i < used; ++i) {
        for (j = i; j != 0u && order[candidates[sorted[j - 1u]].query] > order[candidates[i].query]; --j)
            sorted[j] = sorted[j - 1u];
        sorted[j] = i;
    }
    for (i = 0u; i < used; ++i) {
        uint32_t a = sorted[i], cls = candidates[a].region.class_id;
        const int32_t* box = candidates[a].region.bounds;
        if (cls == 18u || box[2] - box[0] < 6 || box[3] - box[1] < 6) removed[a] = 1u;
        if (removed[a] != 0u) continue;
        for (j = i + 1u; j < used && removed[a] == 0u; ++j) {
            uint32_t b = sorted[j], other = candidates[b].region.class_id;
            double overlap;
            if (removed[b] != 0u || other == 18u) continue;
            overlap = quad_overlap(&candidates[a], &candidates[b]);
            if ((cls == 15u || other == 15u) && overlap > 0.5) {
                if (cls == 15u) removed[a] = 1u;
                if (other == 15u) removed[b] = 1u;
            } else if (overlap > 0.7) {
                int visual = layout_visual(cls), other_visual = layout_visual(other);
                if (cls != other && (visual || other_visual) &&
                    ((cls != 21u && other != 21u) || (visual && other_visual))) continue;
                if (candidates[a].area >= candidates[b].area) removed[b] = 1u;
                else removed[a] = 1u;
            }
        }
    }
    for (i = 0u; i < used; ++i) written += removed[i] == 0u;
    *count = written;
    if (regions == NULL) return LW_STATUS_OK;
    if (capacity < written) return LW_STATUS_OUT_OF_BOUNDS;
    written = 0u;
    for (i = 0u; i < used; ++i) {
        uint32_t idx = sorted[i];
        if (removed[idx] != 0u) continue;
        regions[written] = candidates[idx].region;
        if (skip_order[regions[written].class_id] == 0u) regions[written].reading_order = next_order++;
        ++written;
    }
    return LW_STATUS_OK;
}

lw_status lw_document_layout_v4_analyze_bgr_u8(
    lw_document_layout* layout, const uint8_t* source, uint64_t source_bytes,
    uint32_t width, uint32_t height, uint32_t stride, float score_threshold,
    lw_layout_v4_region* regions, uint32_t capacity, uint32_t* count,
    float deformation[5], lw_error* error) {
    lw_document_layout_v4_output* raw;
    lw_status status;
    if (count == NULL || deformation == NULL) return LW_STATUS_INVALID_ARGUMENT;
    *count = 0u;
    raw = (lw_document_layout_v4_output*)malloc(sizeof(*raw));
    if (raw == NULL) return LW_STATUS_OUT_OF_MEMORY;
    status = lw_document_layout_v4_run_bgr_u8(layout, source, source_bytes, width, height, stride,
                                             raw, error);
    if (status == LW_STATUS_OK) {
        status = lw_document_layout_v4_regions(raw, width, height, score_threshold,
                                               regions, capacity, count);
        if (status == LW_STATUS_OK) memcpy(deformation, raw->deformation, sizeof(raw->deformation));
    }
    free(raw);
    return status;
}

static void multiply_matrix(const double left[9], const double right[9], double result[9]) {
    double product[9];
    uint32_t i, j;
    for (i = 0u; i < 3u; ++i)
        for (j = 0u; j < 3u; ++j)
            product[i * 3u + j] = left[i * 3u] * right[j] + left[i * 3u + 1u] * right[3u + j] +
                                  left[i * 3u + 2u] * right[6u + j];
    memcpy(result, product, sizeof(product));
}

static int inverse_matrix(const double m[9], double inverse[9]) {
    const double adjugate[9] = {
        m[4]*m[8] - m[5]*m[7], m[2]*m[7] - m[1]*m[8], m[1]*m[5] - m[2]*m[4],
        m[5]*m[6] - m[3]*m[8], m[0]*m[8] - m[2]*m[6], m[2]*m[3] - m[0]*m[5],
        m[3]*m[7] - m[4]*m[6], m[1]*m[6] - m[0]*m[7], m[0]*m[4] - m[1]*m[3]
    };
    double det = m[0]*adjugate[0] + m[1]*adjugate[3] + m[2]*adjugate[6];
    uint32_t i;
    if (!isfinite(det) || fabs(det) < 1e-12) return 0;
    for (i = 0u; i < 9u; ++i) inverse[i] = adjugate[i] / det;
    return 1;
}

static layout_point map_point(const double m[9], layout_point p) {
    double w = m[6] * p.x + m[7] * p.y + m[8];
    if (fabs(w) < 1e-12) return (layout_point){NAN, NAN};
    return (layout_point){(m[0] * p.x + m[1] * p.y + m[2]) / w,
                          (m[3] * p.x + m[4] * p.y + m[5]) / w};
}

static void page_homography(uint32_t width, uint32_t height, double roll, double shear,
                            double kx, double ky, uint32_t quadrant, double matrix[9]) {
    const double side = fmax(width, height), center = side * 0.5;
    const double out_w = quadrant % 2u == 0u ? width : height;
    const double out_h = quadrant % 2u == 0u ? height : width;
    const double c = cos(roll * RADIANS), s = sin(roll * RADIANS);
    const double rotation[9] = {c, -s, 0, s, c, 0, 0, 0, 1};
    const double deskew[9] = {1, tan(shear * RADIANS), 0, 0, 1, 0, 0, 0, 1};
    const double center_input[9] = {side / width, 0, -center, 0, side / height, -center, 0, 0, 1};
    const double position_output[9] = {out_w / side, 0, out_w * 0.5, 0, out_h / side, out_h * 0.5, 0, 0, 1};
    double keystone[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    if (fmax(fabs(kx), fabs(ky)) <= 1.5) {
        double half = 0.5 * (fabs(kx) + fabs(ky));
        double scale = half > 0.85 ? 0.85 / half : 1.0;
        keystone[6] = kx * scale / side;
        keystone[7] = ky * scale / side;
    }
    multiply_matrix(keystone, center_input, matrix);
    multiply_matrix(rotation, matrix, matrix);
    multiply_matrix(deskew, matrix, matrix);
    multiply_matrix(position_output, matrix, matrix);
}

lw_layout_correction lw_document_layout_v4_plan_correction(
    uint32_t width, uint32_t height, const float deformation[5],
    uint32_t* quarter_turns, double homography[9]) {
    double roll, confidence, shear, kx, ky, angle, quarter, tilt;
    uint32_t quadrant;
    if (quarter_turns == NULL || homography == NULL) return LW_LAYOUT_CORRECTION_NONE;
    *quarter_turns = 0u;
    if (deformation == NULL || !width || !height) return LW_LAYOUT_CORRECTION_NONE;
    roll = deformation[0]; confidence = deformation[1]; shear = deformation[2];
    kx = deformation[3]; ky = deformation[4];
    if (!isfinite(roll) || !isfinite(confidence) || confidence < 0.9f || !isfinite(shear) ||
        fabs(shear) >= 89.0 || !isfinite(kx) || !isfinite(ky)) return LW_LAYOUT_CORRECTION_NONE;
    angle = fmod(roll, 360.0);
    quarter = round_even(angle / 90.0);
    tilt = fmax(atan(fabs(kx) * height / (2.0 * width)), atan(fabs(ky) * width / (2.0 * height)));
    quadrant = (uint32_t)((int32_t)quarter + 4) % 4u;
    *quarter_turns = (4u - quadrant) % 4u;
    if (fabs(angle - quarter * 90.0) >= 2.0 || fabs(shear) >= 2.0 || tilt >= 2.0 * RADIANS) {
        page_homography(width, height, angle, shear, kx, ky, quadrant, homography);
        return LW_LAYOUT_CORRECTION_HOMOGRAPHY;
    }
    return quadrant ? LW_LAYOUT_CORRECTION_QUARTER_TURN : LW_LAYOUT_CORRECTION_NONE;
}

/* Returns min-x, min-y, width, height. */
static void quad_extent(const layout_point quad[4], double extent[4]) {
    uint32_t i;
    double left = quad[0].x, top = quad[0].y, right = left, bottom = top;
    for (i = 1u; i < 4u; ++i) {
        left = fmin(left, quad[i].x); right = fmax(right, quad[i].x);
        top = fmin(top, quad[i].y); bottom = fmax(bottom, quad[i].y);
    }
    extent[0] = left; extent[1] = top; extent[2] = right - left; extent[3] = bottom - top;
}

static int plan_warp(const layout_point original[4], const double forward[9], layout_point polygon[4],
                     double inverse[9], uint32_t* width, uint32_t* height) {
    double src[4], dst[4], scale, growth, area, warped_area, w, h;
    double transform[9] = {0};
    uint32_t i;
    for (i = 0u; i < 4u; ++i) {
        polygon[i] = map_point(forward, original[i]);
        if (!isfinite(polygon[i].x) || !isfinite(polygon[i].y)) return 0;
    }
    quad_extent(original, src);
    quad_extent(polygon, dst);
    area = fabs(polygon_area(original, 4u));
    warped_area = fabs(polygon_area(polygon, 4u));
    if (area <= 0.0 || warped_area <= 0.0) return 0;
    scale = sqrt(area / warped_area);
    growth = fmax(fmin(dst[2], dst[3]) * scale / fmax(fmin(src[2], src[3]), 1.0),
                  fmax(dst[2], dst[3]) * scale / fmax(fmax(src[2], src[3]), 1.0));
    if (growth > 4.0) scale *= 4.0 / growth;
    w = round_even(dst[2] * scale); h = round_even(dst[3] * scale);
    if (!(w >= 2 && h >= 2 && w <= INT32_MAX / 4 && h <= INT32_MAX / 4) ||
        w * h * 3.0 > INT32_MAX) return 0;
    transform[0] = scale; transform[2] = -dst[0] * scale;
    transform[4] = scale; transform[5] = -dst[1] * scale; transform[8] = 1.0;
    multiply_matrix(transform, forward, transform);
    if (!inverse_matrix(transform, inverse)) return 0;
    for (i = 0u; i < 4u; ++i) {
        polygon[i].x = round_even((polygon[i].x - dst[0]) * scale);
        polygon[i].y = round_even((polygon[i].y - dst[1]) * scale);
    }
    *width = (uint32_t)w; *height = (uint32_t)h;
    return 1;
}

static int inside_quad(const layout_point polygon[4], layout_point p) {
    int inside = 0;
    uint32_t i;
    for (i = 0u; i < 4u; ++i) {
        layout_point a = polygon[i], b = polygon[(i + 1u) % 4u];
        if (fabs(cross(a, b, p)) < 1e-9 && p.x >= fmin(a.x, b.x) && p.x <= fmax(a.x, b.x) &&
            p.y >= fmin(a.y, b.y) && p.y <= fmax(a.y, b.y)) return 1;
        if ((a.y > p.y) != (b.y > p.y) && p.x < a.x + (b.x - a.x) * (p.y - a.y) / (b.y - a.y))
            inside = !inside;
    }
    return inside;
}

static void bilinear_white(const uint8_t* pixels, uint32_t width, uint32_t height, uint32_t stride,
                           layout_point p, uint8_t dst[3]) {
    double sum[3] = {0};
    int64_t x0, y0, dx, dy;
    uint32_t channel;
    if (!(p.x > -1.0 && p.x < width && p.y > -1.0 && p.y < height)) {
        memset(dst, 255, 3u);
        return;
    }
    x0 = (int64_t)floor(p.x); y0 = (int64_t)floor(p.y);
    for (dy = 0; dy <= 1; ++dy) {
        for (dx = 0; dx <= 1; ++dx) {
            int64_t x = x0 + dx, y = y0 + dy;
            double weight = (1.0 - fabs(p.x - (double)x)) * (1.0 - fabs(p.y - (double)y));
            const uint8_t white[3] = {255u, 255u, 255u};
            const uint8_t* pixel = x >= 0 && x < width && y >= 0 && y < height ?
                pixels + (size_t)y * stride + (size_t)x * 3u : white;
            for (channel = 0u; channel < 3u; ++channel) sum[channel] += pixel[channel] * weight;
        }
    }
    for (channel = 0u; channel < 3u; ++channel) dst[channel] = (uint8_t)floor(sum[channel] + 0.5);
}

lw_status lw_document_layout_v4_rectify_bgr_u8(
    const uint8_t* source, uint64_t source_bytes, uint32_t width, uint32_t height, uint32_t stride,
    const lw_layout_v4_region* region, const float deformation[5], uint8_t* crop, uint64_t capacity,
    uint32_t* crop_width, uint32_t* crop_height, uint64_t* crop_bytes, lw_layout_correction* correction) {
    lw_layout_correction kind = LW_LAYOUT_CORRECTION_NONE;
    layout_point original[4], polygon[4];
    double forward[9], inverse[9];
    uint64_t image_bytes, required;
    uint32_t left, top, right, bottom, base_w, base_h, w, h, turns = 0u, i, x, y;
    if (crop_width != NULL) *crop_width = 0u;
    if (crop_height != NULL) *crop_height = 0u;
    if (crop_bytes != NULL) *crop_bytes = 0u;
    if (correction != NULL) *correction = kind;
    if (source == NULL || region == NULL || crop_width == NULL || crop_height == NULL || crop_bytes == NULL ||
        width == 0u || height == 0u || width > INT32_MAX || height > INT32_MAX ||
        (uint64_t)width * 3u > stride || (crop == NULL && capacity != 0u)) return LW_STATUS_INVALID_ARGUMENT;
    image_bytes = (uint64_t)(height - 1u) * stride + (uint64_t)width * 3u;
    if (source_bytes < image_bytes || image_bytes > SIZE_MAX) return LW_STATUS_INVALID_ARGUMENT;
    left = (uint32_t)fmax(0.0, fmin(width, region->bounds[0]));
    top = (uint32_t)fmax(0.0, fmin(height, region->bounds[1]));
    right = (uint32_t)fmax(0.0, fmin(width, region->bounds[2]));
    bottom = (uint32_t)fmax(0.0, fmin(height, region->bounds[3]));
    if (right <= left || bottom <= top) return LW_STATUS_OK;
    read_corners(region, original);
    for (i = 0u; i < 4u; ++i)
        if (!isfinite(original[i].x) || !isfinite(original[i].y)) return LW_STATUS_INVALID_ARGUMENT;
    base_w = w = right - left; base_h = h = bottom - top;
    kind = lw_document_layout_v4_plan_correction(width, height, deformation, &turns, forward);
    if (kind == LW_LAYOUT_CORRECTION_HOMOGRAPHY &&
        !plan_warp(original, forward, polygon, inverse, &w, &h)) {
        kind = turns ? LW_LAYOUT_CORRECTION_QUARTER_TURN : LW_LAYOUT_CORRECTION_NONE;
    }
    if (kind == LW_LAYOUT_CORRECTION_QUARTER_TURN && turns % 2u != 0u) {
        w = base_h; h = base_w;
    }
    if (kind != LW_LAYOUT_CORRECTION_HOMOGRAPHY) {
        for (i = 0u; i < 4u; ++i) polygon[i] = (layout_point){trunc(original[i].x), trunc(original[i].y)};
    }
    required = (uint64_t)w * h * 3u;
    if (required > SIZE_MAX) return LW_STATUS_OUT_OF_BOUNDS;
    *crop_width = w; *crop_height = h; *crop_bytes = required;
    if (correction != NULL) *correction = kind;
    if (crop == NULL) return LW_STATUS_OK;
    if (capacity < required) return LW_STATUS_OUT_OF_BOUNDS;
    for (y = 0u; y < h; ++y) {
        for (x = 0u; x < w; ++x) {
            uint8_t* dst = crop + ((size_t)y * w + x) * 3u;
            if (kind == LW_LAYOUT_CORRECTION_HOMOGRAPHY) {
                layout_point p = {x, y};
                if (inside_quad(polygon, p)) bilinear_white(source, width, height, stride, map_point(inverse, p), dst);
                else memset(dst, 255, 3u);
            } else {
                uint32_t sx = x, sy = y;
                if (turns == 1u) { sx = base_w - 1u - y; sy = x; }
                else if (turns == 2u) { sx = base_w - 1u - x; sy = base_h - 1u - y; }
                else if (turns == 3u) { sx = y; sy = base_h - 1u - x; }
                sx += left; sy += top;
                if (inside_quad(polygon, (layout_point){sx, sy}))
                    memcpy(dst, source + (size_t)sy * stride + (size_t)sx * 3u, 3u);
                else memset(dst, 255, 3u);
            }
        }
    }
    return LW_STATUS_OK;
}
