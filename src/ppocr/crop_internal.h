#ifndef LW_CROP_INTERNAL_H
#define LW_CROP_INTERNAL_H

/* Internal quadrilateral crop helpers shared by the composed OCR pipeline. */

#include "lw_infer.h"

#include <stdint.h>

lw_status lw_crop_quad_size(const lw_detection_box* box, uint32_t* crop_width,
                            uint32_t* crop_height, uint64_t* crop_byte_count);

lw_status lw_crop_quad_bgr_u8(const uint8_t* source, uint64_t source_byte_count,
                              uint32_t source_width, uint32_t source_height, uint32_t source_stride,
                              const lw_detection_box* box, uint8_t* crop, uint64_t crop_capacity,
                              uint32_t* crop_width, uint32_t* crop_height,
                              uint64_t* crop_byte_count);

/* Row-band variant for the parallel crop phase: identical per-pixel math,
 * restricted to [row_begin, row_end) of the unrotated source rows. */
lw_status lw_crop_quad_bgr_u8_band(const uint8_t* source, uint64_t source_byte_count,
                                   uint32_t source_width, uint32_t source_height,
                                   uint32_t source_stride, const lw_detection_box* box,
                                   uint8_t* crop, uint64_t crop_capacity,
                                   uint32_t* crop_width, uint32_t* crop_height,
                                   uint64_t* crop_byte_count, uint32_t row_begin,
                                   uint32_t row_end);

/* Sample edge positions by cumulative arc length, retaining both endpoints. */
lw_status lw_crop_resample_edge(const lw_polygon_point* edge, uint32_t count,
                                lw_polygon_point* samples, uint32_t sample_count);

/* Split a closed curved text outline into paired samples in reading direction. */
lw_status lw_crop_split_seal_edges(const lw_polygon_point* polygon, uint32_t count,
                                    lw_polygon_point* top, lw_polygon_point* bottom,
                                    uint32_t samples);

/* Rectify two correspondingly ordered edges into one packed BGR line. */
lw_status lw_crop_strip_bgr_u8(const uint8_t* source, uint64_t source_bytes,
                               uint32_t width, uint32_t height, uint32_t stride,
                               const lw_polygon_point* top, const lw_polygon_point* bottom,
                               uint32_t points, uint8_t* target, uint64_t capacity,
                               uint32_t* crop_width, uint32_t* crop_height);

uint32_t lw_crop_quad_unrotated_height(const lw_detection_box* box);

void lw_rotate_bgr_u8_180(uint8_t* pixels, uint32_t width, uint32_t height);

#endif
