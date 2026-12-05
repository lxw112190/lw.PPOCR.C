#ifndef LW_DB_GEOMETRY_INTERNAL_H
#define LW_DB_GEOMETRY_INTERNAL_H

#include "det_internal.h"

#include <stddef.h>

/* Keep allocation overflow checks meaningful on both 32-bit and 64-bit
 * targets. Passing the count through uint64_t avoids comparisons that GCC can
 * prove are always false when the original count is only uint32_t. */
static inline int lw_db_allocation_fits(uint64_t count, size_t element_size) {
    return element_size != 0u && count <= (uint64_t)(SIZE_MAX / element_size);
}

/* Trace an eight-connected foreground contour from its first raster pixel.
 * A null points buffer queries the number of vertices after collinear removal. */
lw_status lw_db_trace_contour(const uint8_t* bitmap, uint32_t width, uint32_t height,
                             uint32_t seed, det_point* points, uint32_t capacity,
                             uint32_t* point_count);

/* Requires scratch for twice the number of input points. May reorder points. */
int lw_db_fit_minimum_quad(det_point* points, uint32_t count, det_point* hull,
                           det_point quad[4], float* area);

/* Score the contour and map the outer boundary of its round raster
 * dilation into source pixels. The points remain in workspace->unclip_result
 * until the next workspace use. Rejected candidates produce zero points. */
lw_status lw_db_prepare_polygon(const det_point* contour, uint32_t count,
                                const float* prediction, uint32_t map_width, uint32_t map_height,
                                float box_threshold, float unclip_ratio,
                                uint32_t source_width, uint32_t source_height,
                                lw_db_postprocess_workspace* workspace,
                                uint32_t* point_count, float* score);

/* Fit one contour with at least three points in workspace->points. Append the
 * box only on acceptance. Hull allocation failures propagate to the map scan,
 * while polygon scratch failure rejects the candidate. */
lw_status lw_db_fit_candidate(
    uint32_t point_count, const float* prediction, uint32_t map_width, uint32_t map_height,
    float box_threshold, float unclip_ratio, uint32_t source_width, uint32_t source_height,
    lw_db_postprocess_workspace* workspace, lw_pipeline_component_profile* profile,
    uint32_t* result_count);

#endif
