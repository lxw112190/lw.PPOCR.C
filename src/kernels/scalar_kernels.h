#ifndef LW_SCALAR_KERNELS_H
#define LW_SCALAR_KERNELS_H

/*
 * Internal numeric-kernel contract. The scalar entry points are the portable
 * correctness baseline; selected wrappers may dispatch to SSE2 or AVX2 only
 * after validation has proved that dimensions and buffers are safe.
 */

#include "lw_infer.h"

#include <stdint.h>

typedef enum lw_scalar_binary_op {
    LW_SCALAR_BINARY_ADD = 1,
    LW_SCALAR_BINARY_MUL = 2,
    LW_SCALAR_BINARY_DIV = 3,
    LW_SCALAR_BINARY_SUB = 4,
    LW_SCALAR_BINARY_POW = 5,
    LW_SCALAR_BINARY_PRELU = 6
} lw_scalar_binary_op;

void lw_scalar_binary_contiguous_f32(lw_scalar_binary_op operation, const float* left,
                                     const float* right, float* output, uint64_t element_count);
void lw_scalar_binary_right_scalar_f32(lw_scalar_binary_op operation, const float* left,
                                       float right, float* output, uint64_t element_count);

lw_status lw_scalar_binary_f32(lw_scalar_binary_op operation, const float* left, uint32_t left_rank,
                               const int32_t* left_dimensions, const float* right,
                               uint32_t right_rank, const int32_t* right_dimensions, float* output,
                               uint32_t output_rank, const int32_t* output_dimensions);

lw_status lw_scalar_relu_f32(const float* input, float* output, uint64_t element_count);
lw_status lw_scalar_erf_f32(const float* input, float* output, uint64_t element_count);
void lw_scalar_gelu_exact_f32(const float* input, float* output, uint64_t element_count);
lw_status lw_scalar_hard_sigmoid_f32(const float* input, float* output, uint64_t element_count,
                                     float alpha, float beta);
lw_status lw_scalar_sigmoid_f32(const float* input, float* output, uint64_t element_count);
lw_status lw_scalar_sqrt_f32(const float* input, float* output, uint64_t element_count);
lw_status lw_scalar_softmax_f32(const float* input, float* output, uint32_t rank,
                                const int32_t* dimensions, int32_t axis);
lw_status lw_ctc_greedy_softmax_contiguous_f32(const float* input, uint32_t* best_indices,
                                               float* emitted_probabilities,
                                               uint64_t row_count, uint64_t axis_count);
lw_status lw_ctc_greedy_softmax_masked_f32(const float* input, const uint8_t* mask,
                                         uint32_t* best_indices, float* emitted_probabilities,
                                         uint32_t row_count, uint32_t axis_count);
lw_status lw_ctc_emitted_softmax_contiguous_f32(const float* input,
                                                const uint32_t* best_indices,
                                                float* emitted_probabilities,
                                                uint64_t row_count, uint64_t axis_count);
lw_status lw_scalar_transpose_f32(const float* input, float* output, uint32_t rank,
                                  const int32_t* input_dimensions, uint32_t permutation_count,
                                  const int32_t* permutation, const int32_t* output_dimensions);
lw_status lw_scalar_squeeze_f32(const float* input, float* output, uint32_t input_rank,
                                const int32_t* input_dimensions, uint32_t axes_count,
                                const int32_t* axes, uint32_t output_rank,
                                const int32_t* output_dimensions);
lw_status lw_scalar_unsqueeze_f32(const float* input, float* output, uint32_t input_rank,
                                  const int32_t* input_dimensions, uint32_t axes_count,
                                  const int32_t* axes, uint32_t output_rank,
                                  const int32_t* output_dimensions);
lw_status lw_scalar_reshape_f32(const float* input, float* output, uint32_t input_rank,
                                const int32_t* input_dimensions, uint32_t output_rank,
                                const int32_t* output_dimensions);
lw_status lw_scalar_concat_f32(const float* const* inputs, uint32_t input_count,
                               const uint32_t* input_ranks, const int32_t* const* input_dimensions,
                               float* output, uint32_t output_rank,
                               const int32_t* output_dimensions, int32_t axis);
lw_status lw_scalar_pad_reflect_f32(const float* input, float* output, uint32_t rank,
                                    const int32_t* source, const int32_t* target,
                                    const int32_t* padding);
void lw_scalar_resize_align_corners_f32(const float* input, float* output,
                                        const int32_t* source, const int32_t* target,
                                        uint32_t half_pixel);
void lw_scalar_grid_sample_zeros_f32(const float* input, const float* grid, float* output,
                                     const int32_t* input_dims, const int32_t* output_dims,
                                     uint32_t align_corners);
/* Sorted TopK with ascending source indices as the tie breaker. */
lw_status lw_scalar_topk_f32(const float* input, float* values, int64_t* indices,
                             uint64_t outer, uint32_t axis_length, uint64_t inner,
                             uint32_t k, uint32_t largest);
lw_status lw_scalar_resize_nearest_f32(const float* input, float* output, uint32_t rank,
                                       const int32_t* input_dimensions,
                                       const int32_t* output_dimensions, const float* scales);
lw_status lw_scalar_slice_f32(const float* input, float* output, uint32_t rank,
                              const int32_t* input_dimensions, const int32_t* output_dimensions,
                              uint32_t slice_count, const int32_t* starts, const int32_t* ends,
                              const int32_t* axes, const int32_t* steps);
lw_status lw_scalar_reduce_mean_f32(const float* input, float* output, uint32_t input_rank,
                                    const int32_t* input_dimensions, uint32_t axes_count,
                                    const int32_t* axes, uint32_t keep_dimensions,
                                    uint32_t no_op_with_empty_axes, uint32_t output_rank,
                                    const int32_t* output_dimensions);
lw_status lw_scalar_average_pool2d_f32(const float* input, float* output,
                                       const int32_t input_dimensions[4],
                                       const int32_t output_dimensions[4], const int32_t kernel[2],
                                       const int32_t strides[2], const int32_t pads[4],
                                       uint32_t ceil_mode, uint32_t count_include_pad);
lw_status lw_scalar_max_pool2d_f32(const float* input, float* output,
                                   const int32_t input_dimensions[4],
                                   const int32_t output_dimensions[4], const int32_t kernel[2],
                                   const int32_t strides[2], const int32_t pads[4],
                                   uint32_t ceil_mode);
lw_status lw_scalar_matmul_shared_f32(const float* input, const float* weights, float* output,
                                      uint32_t batch_count, uint32_t rows, uint32_t inner_dimension,
                                      uint32_t columns);
lw_status lw_scalar_matmul_f32(const float* input, const float* weights, float* output,
                               uint32_t input_rank, const int32_t* input_dimensions,
                               uint32_t weights_rank, const int32_t* weights_dimensions,
                               uint32_t output_rank, const int32_t* output_dimensions);
lw_status lw_matmul_shared_f32(const float* input, const float* weights, float* output,
                               uint32_t batch_count, uint32_t rows, uint32_t inner_dimension,
                               uint32_t columns);
lw_status lw_scalar_conv2d_f32(const float* input, const float* weights, const float* bias,
                               uint32_t bias_count, float* output,
                               const int32_t input_dimensions[4],
                               const int32_t weight_dimensions[4],
                               const int32_t output_dimensions[4], const int32_t kernel[2],
                               const int32_t strides[2], const int32_t dilations[2],
                               const int32_t pads[4], uint32_t groups);
lw_status lw_scalar_conv_transpose2d_f32(
    const float* input, const float* weights, const float* bias, uint32_t bias_count, float* output,
    const int32_t input_dimensions[4], const int32_t weight_dimensions[4],
    const int32_t output_dimensions[4], const int32_t kernel[2], const int32_t strides[2],
    const int32_t dilations[2], const int32_t pads[4], uint32_t groups);
void lw_scalar_conv_transpose2x2_stride2_f32(
    const float* input, const float* weights, const float* bias, float* output,
    const int32_t input_dimensions[4], const int32_t output_dimensions[4]);
void lw_scalar_conv_transpose2x2_stride2_range_f32(
    const float* input, const float* weights, const float* bias, float* output,
    const int32_t input_dimensions[4], const int32_t output_dimensions[4],
    uint32_t output_channel_begin, uint32_t output_channel_end);
void lw_scalar_conv1x1_unit_f32(const float* input, const float* weights, const float* bias,
                                float* output, const int32_t input_dimensions[4],
                                const int32_t output_dimensions[4], uint32_t groups,
                                uint32_t input_channels_per_group,
                                uint32_t output_channels_per_group);
void lw_scalar_depthwise_conv3x3_unit_pad1_f32(const float* input, const float* weights,
                                               const float* bias, float* output,
                                               const int32_t dimensions[4]);
void lw_scalar_depthwise_conv3x3_stride2x1_pad1_f32(
    const float* input, const float* weights, const float* bias, float* output,
    const int32_t input_dimensions[4], const int32_t output_dimensions[4]);
void lw_scalar_depthwise_conv5x5_unit_pad2_f32(const float* input, const float* weights,
                                               const float* bias, float* output,
                                               const int32_t dimensions[4]);
void lw_scalar_conv3x3_unit_pad1_f32(const float* input, const float* weights, const float* bias,
                                     float* output, const int32_t input_dimensions[4],
                                     const int32_t output_dimensions[4]);
void lw_scalar_conv2x2_unit_pad_end1_f32(const float* input, const float* weights,
                                         const float* bias, float* output,
                                         const int32_t input_dimensions[4],
                                         const int32_t output_dimensions[4]);
void lw_scalar_conv3x3_stride2_pad1_f32(const float* input, const float* weights, const float* bias,
                                        float* output, const int32_t input_dimensions[4],
                                        const int32_t output_dimensions[4]);
lw_status lw_scalar_batch_normalization_f32(const float* input, const float* scale,
                                            const float* bias, const float* mean,
                                            const float* variance, uint32_t parameter_count,
                                            float epsilon, float* output, uint32_t rank,
                                            const int32_t* dimensions);

#endif
