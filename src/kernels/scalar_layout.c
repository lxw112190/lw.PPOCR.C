#include "scalar_kernels.h"
#include "cpu_features.h"
#include "simd_kernels.h"

/* Shape-preserving data movement: transpose, reshape, concat and resize. */

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

static int topk_better(float a, int64_t ai, float b, int64_t bi, uint32_t largest) {
    if (a == b) return ai < bi;
    if (isnan(a)) return isnan(b) && ai < bi;
    if (isnan(b)) return 1;
    return largest != 0u ? a > b : a < b;
}

static void topk_push_down(float* values, int64_t* indices, size_t stride,
                           uint32_t count, float value, int64_t index, uint32_t largest) {
    uint32_t slot = 0u;
    while (slot < count / 2u) {
        uint32_t child = slot * 2u + 1u;
        size_t offset = (size_t)child * stride;
        if (child + 1u < count &&
            topk_better(values[offset], indices[offset], values[offset + stride],
                        indices[offset + stride], largest)) {
            ++child;
            offset += stride;
        }
        if (!topk_better(value, index, values[offset], indices[offset], largest)) break;
        values[(size_t)slot * stride] = values[offset];
        indices[(size_t)slot * stride] = indices[offset];
        slot = child;
    }
    values[(size_t)slot * stride] = value;
    indices[(size_t)slot * stride] = index;
}

lw_status lw_scalar_topk_f32(const float* input, float* values, int64_t* indices,
                             uint64_t outer, uint32_t axis_length, uint64_t inner,
                             uint32_t k, uint32_t largest) {
    uint64_t block;
    if (input == NULL || values == NULL || indices == NULL || outer == 0u || inner == 0u ||
        k == 0u || k > axis_length || largest > 1u)
        return LW_STATUS_INVALID_ARGUMENT;
    if (outer > (SIZE_MAX / sizeof(float)) / axis_length / inner ||
        outer > (SIZE_MAX / sizeof(int64_t)) / k / inner)
        return LW_STATUS_OUT_OF_BOUNDS;
    for (block = 0u; block < outer; ++block) {
        uint64_t lane;
        for (lane = 0u; lane < inner; ++lane) {
            const float* source = input + (size_t)(block * axis_length * inner + lane);
            size_t base = (size_t)(block * k * inner + lane);
            float* best = values + base;
            int64_t* idx = indices + base;
            uint32_t i;
            /* Keep the worst retained pair at the root of a size-k heap. */
            for (i = 0u; i < k; ++i) {
                uint32_t slot = i;
                float value = source[(size_t)i * (size_t)inner];
                while (slot != 0u) {
                    uint32_t parent = (slot - 1u) / 2u;
                    size_t offset = (size_t)parent * (size_t)inner;
                    if (!topk_better(best[offset], idx[offset], value, i, largest)) break;
                    best[(size_t)slot * (size_t)inner] = best[offset];
                    idx[(size_t)slot * (size_t)inner] = idx[offset];
                    slot = parent;
                }
                best[(size_t)slot * (size_t)inner] = value;
                idx[(size_t)slot * (size_t)inner] = i;
            }
            for (; i < axis_length; ++i) {
                float value = source[(size_t)i * (size_t)inner];
                if (topk_better(value, i, best[0], idx[0], largest))
                    topk_push_down(best, idx, (size_t)inner, k, value, i, largest);
            }
            for (i = k - 1u; i != 0u; --i) {
                size_t offset = (size_t)i * (size_t)inner;
                float value = best[offset];
                int64_t index = idx[offset];
                best[offset] = best[0];
                idx[offset] = idx[0];
                topk_push_down(best, idx, (size_t)inner, i, value, index, largest);
            }
        }
    }
    return LW_STATUS_OK;
}

static int normalize_axis(int32_t axis, uint32_t rank, uint32_t* normalized) {
    int64_t value = axis;
    if (value < 0) {
        value += rank;
    }
    if (value < 0 || value >= rank) {
        return 0;
    }
    *normalized = (uint32_t)value;
    return 1;
}

static lw_status tensor_element_count(uint32_t rank, const int32_t* dimensions, uint64_t* count) {
    uint64_t value = 1u;
    uint32_t index;
    if (rank > LW_MAX_DIMS || (rank != 0u && dimensions == NULL)) {
        return LW_STATUS_INVALID_SHAPE;
    }
    for (index = 0u; index < rank; ++index) {
        if (dimensions[index] <= 0 || value > UINT64_MAX / (uint32_t)dimensions[index]) {
            return LW_STATUS_INVALID_SHAPE;
        }
        value *= (uint32_t)dimensions[index];
    }
    if (value > (uint64_t)(SIZE_MAX / sizeof(float))) {
        return LW_STATUS_OUT_OF_BOUNDS;
    }
    *count = value;
    return LW_STATUS_OK;
}

static lw_status copy_reshape(const float* input, float* output, uint64_t element_count) {
    if (input == NULL || output == NULL) {
        return LW_STATUS_INVALID_ARGUMENT;
    }
    if (input != output) {
        memcpy(output, input, (size_t)element_count * sizeof(float));
    }
    return LW_STATUS_OK;
}

static int integer_resize_factor(float scale, int32_t input_dimension, int32_t output_dimension,
                                 uint32_t* factor) {
    uint32_t candidate;
    if (output_dimension % input_dimension != 0) {
        return 0;
    }
    candidate = (uint32_t)(output_dimension / input_dimension);
    if (candidate == 0u || (float)candidate != scale) {
        return 0;
    }
    *factor = candidate;
    return 1;
}

static void resize_nchw_integer_spatial_f32(const float* input, float* output,
                                            const int32_t* input_dimensions,
                                            const int32_t* output_dimensions,
                                            uint32_t height_factor, uint32_t width_factor) {
    const uint32_t batch_count = (uint32_t)input_dimensions[0];
    const uint32_t channels = (uint32_t)input_dimensions[1];
    const uint32_t input_height = (uint32_t)input_dimensions[2];
    const uint32_t input_width = (uint32_t)input_dimensions[3];
    const uint32_t output_height = (uint32_t)output_dimensions[2];
    const uint32_t output_width = (uint32_t)output_dimensions[3];
    uint32_t batch;
    for (batch = 0u; batch < batch_count; ++batch) {
        uint32_t channel;
        for (channel = 0u; channel < channels; ++channel) {
            uint64_t input_plane =
                ((uint64_t)batch * channels + channel) * input_height * input_width;
            uint64_t output_plane =
                ((uint64_t)batch * channels + channel) * output_height * output_width;
            uint32_t input_y;
            for (input_y = 0u; input_y < input_height; ++input_y) {
                const float* source_row = input + (size_t)(input_plane + input_y * input_width);
                float* first_output_row =
                    output +
                    (size_t)(output_plane + (uint64_t)input_y * height_factor * output_width);
                uint32_t input_x;
                for (input_x = 0u; input_x < input_width; ++input_x) {
                    uint32_t repeat_x;
                    for (repeat_x = 0u; repeat_x < width_factor; ++repeat_x) {
                        first_output_row[(size_t)input_x * width_factor + repeat_x] =
                            source_row[input_x];
                    }
                }
                for (uint32_t repeat_y = 1u; repeat_y < height_factor; ++repeat_y) {
                    memcpy(first_output_row + (size_t)repeat_y * output_width, first_output_row,
                           (size_t)output_width * sizeof(float));
                }
            }
        }
    }
}

lw_status lw_scalar_transpose_f32(const float* input, float* output, uint32_t rank,
                                  const int32_t* input_dimensions, uint32_t permutation_count,
                                  const int32_t* permutation, const int32_t* output_dimensions) {
    uint64_t input_strides[LW_MAX_DIMS] = {0u};
    int used[LW_MAX_DIMS] = {0};
    uint64_t element_count;
    uint64_t stride = 1u;
    uint64_t output_index;
    uint32_t axis;
    lw_status status;
    if (input == NULL || output == NULL || input == output) {
        return LW_STATUS_INVALID_ARGUMENT;
    }
    if (rank > LW_MAX_DIMS || permutation_count != rank ||
        (rank != 0u && (permutation == NULL || output_dimensions == NULL))) {
        return LW_STATUS_INVALID_SHAPE;
    }
    status = tensor_element_count(rank, input_dimensions, &element_count);
    if (status != LW_STATUS_OK) {
        return status;
    }
    for (axis = rank; axis > 0u; --axis) {
        input_strides[axis - 1u] = stride;
        stride *= (uint32_t)input_dimensions[axis - 1u];
    }
    for (axis = 0u; axis < rank; ++axis) {
        int32_t source_axis = permutation[axis];
        if (source_axis < 0 || (uint32_t)source_axis >= rank || used[source_axis] ||
            output_dimensions[axis] != input_dimensions[source_axis]) {
            return LW_STATUS_INVALID_SHAPE;
        }
        used[source_axis] = 1;
    }
    /* Attention exchanges two adjacent axes. Move the trailing feature
     * vector as one block, or transpose each scalar matrix in registers. */
    for (axis = 0u; axis < rank && permutation[axis] == (int32_t)axis; ++axis) {}
    if (axis + 1u < rank && permutation[axis] == (int32_t)axis + 1 &&
        permutation[axis + 1u] == (int32_t)axis) {
        uint32_t end = axis + 2u;
        while (end < rank && permutation[end] == (int32_t)end) ++end;
        if (end == rank) {
            uint32_t rows = (uint32_t)input_dimensions[axis];
            uint32_t cols = (uint32_t)input_dimensions[axis + 1u];
            if (element_count > SIZE_MAX / sizeof(float)) return LW_STATUS_OUT_OF_BOUNDS;
            size_t block = (size_t)input_strides[axis + 1u];
            size_t matrix = (size_t)rows * cols * block;
            int avx2 = block == 1u && lw_simd_level_is_avx2(lw_detect_simd_level());
            for (size_t base = 0; base < element_count; base += matrix) {
                if (avx2) {
                    lw_avx2_transpose_2d_f32(input + base, output + base, rows, cols);
                    continue;
                }
                for (size_t r = 0; r < rows; ++r)
                    for (size_t c = 0; c < cols; ++c)
                        memcpy(output + base + (c * rows + r) * block,
                               input + base + (r * cols + c) * block, block * sizeof(float));
            }
            return LW_STATUS_OK;
        }
    }
    for (output_index = 0u; output_index < element_count; ++output_index) {
        uint64_t remaining = output_index;
        uint64_t input_offset = 0u;
        for (axis = rank; axis > 0u; --axis) {
            uint32_t output_axis = axis - 1u;
            uint32_t coordinate = (uint32_t)(remaining % (uint32_t)output_dimensions[output_axis]);
            remaining /= (uint32_t)output_dimensions[output_axis];
            input_offset +=
                (uint64_t)coordinate * input_strides[(uint32_t)permutation[output_axis]];
        }
        output[(size_t)output_index] = input[(size_t)input_offset];
    }
    return LW_STATUS_OK;
}

lw_status lw_scalar_squeeze_f32(const float* input, float* output, uint32_t input_rank,
                                const int32_t* input_dimensions, uint32_t axes_count,
                                const int32_t* axes, uint32_t output_rank,
                                const int32_t* output_dimensions) {
    int squeezed[LW_MAX_DIMS] = {0};
    uint64_t input_count;
    uint64_t output_count;
    uint32_t axis;
    uint32_t output_axis = 0u;
    lw_status status;
    if (axes_count > LW_MAX_DIMS || (axes_count != 0u && axes == NULL)) {
        return LW_STATUS_INVALID_SHAPE;
    }
    status = tensor_element_count(input_rank, input_dimensions, &input_count);
    if (status != LW_STATUS_OK) {
        return status;
    }
    if (axes_count == 0u) {
        for (axis = 0u; axis < input_rank; ++axis) {
            squeezed[axis] = input_dimensions[axis] == 1;
        }
    } else {
        for (axis = 0u; axis < axes_count; ++axis) {
            uint32_t normalized;
            if (!normalize_axis(axes[axis], input_rank, &normalized) || squeezed[normalized] ||
                input_dimensions[normalized] != 1) {
                return LW_STATUS_INVALID_SHAPE;
            }
            squeezed[normalized] = 1;
        }
    }
    for (axis = 0u; axis < input_rank; ++axis) {
        if (!squeezed[axis]) {
            if (output_axis >= output_rank || output_dimensions == NULL ||
                output_dimensions[output_axis] != input_dimensions[axis]) {
                return LW_STATUS_INVALID_SHAPE;
            }
            ++output_axis;
        }
    }
    if (output_axis != output_rank) {
        return LW_STATUS_INVALID_SHAPE;
    }
    status = tensor_element_count(output_rank, output_dimensions, &output_count);
    if (status != LW_STATUS_OK || output_count != input_count) {
        return status == LW_STATUS_OK ? LW_STATUS_INVALID_SHAPE : status;
    }
    return copy_reshape(input, output, input_count);
}

lw_status lw_scalar_unsqueeze_f32(const float* input, float* output, uint32_t input_rank,
                                  const int32_t* input_dimensions, uint32_t axes_count,
                                  const int32_t* axes, uint32_t output_rank,
                                  const int32_t* output_dimensions) {
    int inserted[LW_MAX_DIMS] = {0};
    uint64_t input_count;
    uint64_t output_count;
    uint32_t axis;
    uint32_t input_axis = 0u;
    lw_status status;
    if (input_rank > LW_MAX_DIMS || axes_count > LW_MAX_DIMS ||
        input_rank + axes_count != output_rank || output_rank > LW_MAX_DIMS ||
        (axes_count != 0u && axes == NULL)) {
        return LW_STATUS_INVALID_SHAPE;
    }
    status = tensor_element_count(input_rank, input_dimensions, &input_count);
    if (status != LW_STATUS_OK) {
        return status;
    }
    for (axis = 0u; axis < axes_count; ++axis) {
        uint32_t normalized;
        if (!normalize_axis(axes[axis], output_rank, &normalized) || inserted[normalized]) {
            return LW_STATUS_INVALID_SHAPE;
        }
        inserted[normalized] = 1;
    }
    for (axis = 0u; axis < output_rank; ++axis) {
        int32_t expected = inserted[axis] ? 1 : input_dimensions[input_axis++];
        if (output_dimensions == NULL || output_dimensions[axis] != expected) {
            return LW_STATUS_INVALID_SHAPE;
        }
    }
    status = tensor_element_count(output_rank, output_dimensions, &output_count);
    if (status != LW_STATUS_OK || output_count != input_count) {
        return status == LW_STATUS_OK ? LW_STATUS_INVALID_SHAPE : status;
    }
    return copy_reshape(input, output, input_count);
}

lw_status lw_scalar_reshape_f32(const float* input, float* output, uint32_t input_rank,
                                const int32_t* input_dimensions, uint32_t output_rank,
                                const int32_t* output_dimensions) {
    uint64_t input_count;
    uint64_t output_count;
    lw_status status = tensor_element_count(input_rank, input_dimensions, &input_count);
    if (status != LW_STATUS_OK) {
        return status;
    }
    status = tensor_element_count(output_rank, output_dimensions, &output_count);
    if (status != LW_STATUS_OK) {
        return status;
    }
    if (input_count != output_count) {
        return LW_STATUS_INVALID_SHAPE;
    }
    return copy_reshape(input, output, input_count);
}

lw_status lw_scalar_concat_f32(const float* const* inputs, uint32_t input_count,
                               const uint32_t* input_ranks, const int32_t* const* input_dimensions,
                               float* output, uint32_t output_rank,
                               const int32_t* output_dimensions, int32_t axis) {
    uint32_t normalized_axis;
    uint64_t outer = 1u;
    uint64_t inner = 1u;
    uint64_t output_count;
    uint64_t concatenated_axis = 0u;
    uint32_t input_index;
    uint32_t dimension_index;
    uint64_t outer_index;
    lw_status status;
    if (inputs == NULL || input_ranks == NULL || input_dimensions == NULL || output == NULL ||
        output_dimensions == NULL || input_count < 1u ||
        !normalize_axis(axis, output_rank, &normalized_axis)) {
        return LW_STATUS_INVALID_ARGUMENT;
    }
    status = tensor_element_count(output_rank, output_dimensions, &output_count);
    if (status != LW_STATUS_OK) {
        return status;
    }
    (void)output_count;
    for (dimension_index = 0u; dimension_index < normalized_axis; ++dimension_index) {
        outer *= (uint32_t)output_dimensions[dimension_index];
    }
    for (dimension_index = normalized_axis + 1u; dimension_index < output_rank; ++dimension_index) {
        inner *= (uint32_t)output_dimensions[dimension_index];
    }
    for (input_index = 0u; input_index < input_count; ++input_index) {
        uint64_t ignored_count;
        if (inputs[input_index] == NULL || inputs[input_index] == output ||
            input_ranks[input_index] != output_rank || input_dimensions[input_index] == NULL) {
            return LW_STATUS_INVALID_ARGUMENT;
        }
        status = tensor_element_count(input_ranks[input_index], input_dimensions[input_index],
                                      &ignored_count);
        if (status != LW_STATUS_OK) {
            return status;
        }
        for (dimension_index = 0u; dimension_index < output_rank; ++dimension_index) {
            if (dimension_index != normalized_axis &&
                input_dimensions[input_index][dimension_index] !=
                    output_dimensions[dimension_index]) {
                return LW_STATUS_INVALID_SHAPE;
            }
        }
        concatenated_axis += (uint32_t)input_dimensions[input_index][normalized_axis];
    }
    if (concatenated_axis != (uint32_t)output_dimensions[normalized_axis]) {
        return LW_STATUS_INVALID_SHAPE;
    }
    for (outer_index = 0u; outer_index < outer; ++outer_index) {
        uint64_t output_axis_offset = 0u;
        for (input_index = 0u; input_index < input_count; ++input_index) {
            uint64_t axis_elements =
                (uint64_t)(uint32_t)input_dimensions[input_index][normalized_axis] * inner;
            uint64_t input_offset = outer_index * axis_elements;
            uint64_t output_offset =
                (outer_index * (uint32_t)output_dimensions[normalized_axis] * inner) +
                output_axis_offset;
            memcpy(output + (size_t)output_offset, inputs[input_index] + (size_t)input_offset,
                   (size_t)axis_elements * sizeof(float));
            output_axis_offset += axis_elements;
        }
    }
    return LW_STATUS_OK;
}

lw_status lw_scalar_resize_nearest_f32(const float* input, float* output, uint32_t rank,
                                       const int32_t* input_dimensions,
                                       const int32_t* output_dimensions, const float* scales) {
    uint64_t input_count;
    uint64_t output_count;
    uint64_t output_index;
    uint64_t input_strides[LW_MAX_DIMS] = {0u};
    uint64_t stride = 1u;
    uint32_t height_factor;
    uint32_t width_factor;
    uint32_t axis;
    lw_status status;
    if (input == NULL || output == NULL || input == output || scales == NULL || rank == 0u ||
        rank > LW_MAX_DIMS || input_dimensions == NULL || output_dimensions == NULL) {
        return LW_STATUS_INVALID_ARGUMENT;
    }
    status = tensor_element_count(rank, input_dimensions, &input_count);
    if (status != LW_STATUS_OK) {
        return status;
    }
    status = tensor_element_count(rank, output_dimensions, &output_count);
    if (status != LW_STATUS_OK) {
        return status;
    }
    (void)input_count;
    for (axis = rank; axis > 0u; --axis) {
        input_strides[axis - 1u] = stride;
        stride *= (uint32_t)input_dimensions[axis - 1u];
    }
    for (axis = 0u; axis < rank; ++axis) {
        double expected;
        if (!isfinite(scales[axis]) || scales[axis] <= 0.0f) {
            return LW_STATUS_INVALID_SHAPE;
        }
        expected = floor((double)input_dimensions[axis] * scales[axis]);
        if (expected != output_dimensions[axis]) {
            return LW_STATUS_INVALID_SHAPE;
        }
    }
    if (rank == 4u && input_dimensions[0] == output_dimensions[0] &&
        input_dimensions[1] == output_dimensions[1] && scales[0] == 1.0f && scales[1] == 1.0f &&
        integer_resize_factor(scales[2], input_dimensions[2], output_dimensions[2],
                              &height_factor) &&
        integer_resize_factor(scales[3], input_dimensions[3], output_dimensions[3],
                              &width_factor)) {
        resize_nchw_integer_spatial_f32(input, output, input_dimensions, output_dimensions,
                                        height_factor, width_factor);
        return LW_STATUS_OK;
    }
    for (output_index = 0u; output_index < output_count; ++output_index) {
        uint64_t remaining = output_index;
        uint64_t input_offset = 0u;
        for (axis = rank; axis > 0u; --axis) {
            uint32_t current_axis = axis - 1u;
            uint32_t coordinate = (uint32_t)(remaining % (uint32_t)output_dimensions[current_axis]);
            uint32_t input_coordinate = (uint32_t)floor((double)coordinate / scales[current_axis]);
            if (input_coordinate >= (uint32_t)input_dimensions[current_axis]) {
                input_coordinate = (uint32_t)input_dimensions[current_axis] - 1u;
            }
            remaining /= (uint32_t)output_dimensions[current_axis];
            input_offset += (uint64_t)input_coordinate * input_strides[current_axis];
        }
        output[(size_t)output_index] = input[(size_t)input_offset];
    }
    return LW_STATUS_OK;
}

static int slice_bounds(int32_t dimension, int32_t start, int32_t end, int32_t step,
                        int32_t* first, int32_t* length) {
    int64_t normalized_start = start;
    int64_t normalized_end = end;
    int64_t count;
    if (dimension <= 0 || step <= 0) {
        return 0;
    }
    if (normalized_start == INT32_MIN) {
        normalized_start = 0;
    } else if (normalized_start < 0) {
        normalized_start += dimension;
    }
    if (normalized_end == INT32_MAX) {
        normalized_end = dimension;
    } else if (normalized_end < 0) {
        normalized_end += dimension;
    }
    if (normalized_start < 0) {
        normalized_start = 0;
    } else if (normalized_start > dimension) {
        normalized_start = dimension;
    }
    if (normalized_end < 0) {
        normalized_end = 0;
    } else if (normalized_end > dimension) {
        normalized_end = dimension;
    }
    count = normalized_end <= normalized_start
                ? 0
                : (normalized_end - normalized_start + step - 1) / step;
    if (count <= 0 || count > INT32_MAX) {
        return 0;
    }
    *first = (int32_t)normalized_start;
    *length = (int32_t)count;
    return 1;
}

lw_status lw_scalar_slice_f32(const float* input, float* output, uint32_t rank,
                              const int32_t* input_dimensions, const int32_t* output_dimensions,
                              uint32_t slice_count, const int32_t* starts, const int32_t* ends,
                              const int32_t* axes, const int32_t* steps) {
    uint64_t input_count;
    uint64_t output_count;
    uint64_t input_strides[LW_MAX_DIMS] = {0u};
    int32_t first[LW_MAX_DIMS];
    int32_t lengths[LW_MAX_DIMS];
    int32_t slice_steps[LW_MAX_DIMS];
    int selected[LW_MAX_DIMS] = {0};
    uint64_t stride = 1u;
    uint64_t output_index;
    uint32_t axis;
    lw_status status;
    if (input == NULL || output == NULL || input == output || input_dimensions == NULL ||
        output_dimensions == NULL || starts == NULL || ends == NULL || axes == NULL ||
        steps == NULL || rank == 0u || rank > LW_MAX_DIMS || slice_count == 0u ||
        slice_count > rank) {
        return LW_STATUS_INVALID_ARGUMENT;
    }
    status = tensor_element_count(rank, input_dimensions, &input_count);
    if (status != LW_STATUS_OK) {
        return status;
    }
    status = tensor_element_count(rank, output_dimensions, &output_count);
    if (status != LW_STATUS_OK) {
        return status;
    }
    for (axis = rank; axis > 0u; --axis) {
        input_strides[axis - 1u] = stride;
        stride *= (uint32_t)input_dimensions[axis - 1u];
    }
    for (axis = 0u; axis < rank; ++axis) {
        first[axis] = 0;
        lengths[axis] = input_dimensions[axis];
        slice_steps[axis] = 1;
    }
    for (axis = 0u; axis < slice_count; ++axis) {
        uint32_t normalized_axis;
        if (!normalize_axis(axes[axis], rank, &normalized_axis) || selected[normalized_axis] ||
            !slice_bounds(input_dimensions[normalized_axis], starts[axis], ends[axis],
                          steps[axis], &first[normalized_axis], &lengths[normalized_axis])) {
            return LW_STATUS_INVALID_SHAPE;
        }
        selected[normalized_axis] = 1;
        slice_steps[normalized_axis] = steps[axis];
    }
    for (axis = 0u; axis < rank; ++axis) {
        if (output_dimensions[axis] != lengths[axis]) {
            return LW_STATUS_INVALID_SHAPE;
        }
    }
    /* Copy contiguous suffixes in one operation, including a partial first
     * dimension of the suffix. Non-unit steps retain the indexed path. */
    uint64_t block = 1u, base = 0u;
    while (rank > 0u && slice_steps[rank - 1u] == 1) {
        --rank;
        base += (uint64_t)first[rank] * input_strides[rank];
        block *= (uint32_t)lengths[rank];
        if (lengths[rank] != input_dimensions[rank]) break;
    }
    for (output_index = 0u; output_index < output_count; output_index += block) {
        uint64_t remaining = output_index / block;
        uint64_t input_offset = base;
        for (axis = rank; axis > 0u; --axis) {
            uint32_t current_axis = axis - 1u;
            uint32_t coordinate =
                (uint32_t)(remaining % (uint32_t)output_dimensions[current_axis]);
            remaining /= (uint32_t)output_dimensions[current_axis];
            input_offset += (uint64_t)(first[current_axis] +
                                       coordinate * (uint32_t)slice_steps[current_axis]) *
                            input_strides[current_axis];
        }
        if (block == 1u) output[(size_t)output_index] = input[(size_t)input_offset];
        else memcpy(output + (size_t)output_index, input + (size_t)input_offset,
                    (size_t)block * sizeof(float));
    }
    return LW_STATUS_OK;
}

/* Plane coordinates beyond the source contribute zero to bilinear sampling. */
static float grid_sample_pixel(const float* plane, int32_t width, int32_t height,
                               int32_t x, int32_t y) {
    if (x < 0 || x >= width || y < 0 || y >= height) return 0.0f;
    return plane[(size_t)y * (uint32_t)width + (uint32_t)x];
}

void lw_scalar_grid_sample_zeros_f32(const float* input, const float* grid, float* output,
                                     const int32_t* input_dims, const int32_t* output_dims,
                                     uint32_t align_corners) {
    int32_t width = input_dims[3];
    int32_t height = input_dims[2];
    size_t input_plane = (size_t)width * (uint32_t)height;
    size_t output_plane = (size_t)output_dims[2] * (uint32_t)output_dims[3];
    int32_t n;
    for (n = 0; n < input_dims[0]; ++n) {
        size_t i;
        for (i = 0u; i < output_plane; ++i) {
            double x = ((double)grid[2u * i] + 1.0) * (width - (int32_t)align_corners) * 0.5;
            double y = ((double)grid[2u * i + 1u] + 1.0) * (height - (int32_t)align_corners) * 0.5;
            int32_t c;
            if (align_corners == 0u) {
                x -= 0.5;
                y -= 0.5;
            }
            if (!isfinite(x) || !isfinite(y) || x <= -1.0 || x >= width ||
                y <= -1.0 || y >= height) {
                for (c = 0; c < input_dims[1]; ++c)
                    output[(size_t)c * output_plane + i] = 0.0f;
            } else {
                int32_t x0 = (int32_t)floor(x);
                int32_t y0 = (int32_t)floor(y);
                float fx = (float)(x - x0);
                float fy = (float)(y - y0);
                for (c = 0; c < input_dims[1]; ++c) {
                    const float* plane = input + (size_t)c * input_plane;
                    float a = grid_sample_pixel(plane, width, height, x0, y0);
                    float b = grid_sample_pixel(plane, width, height, x0 + 1, y0);
                    float d = grid_sample_pixel(plane, width, height, x0, y0 + 1);
                    float e = grid_sample_pixel(plane, width, height, x0 + 1, y0 + 1);
                    output[(size_t)c * output_plane + i] =
                        (a * (1.0f - fx) + b * fx) * (1.0f - fy) +
                        (d * (1.0f - fx) + e * fx) * fy;
                }
            }
        }
        input += input_plane * (uint32_t)input_dims[1];
        output += output_plane * (uint32_t)input_dims[1];
        grid += output_plane * 2u;
    }
}

void lw_scalar_resize_align_corners_f32(const float* input, float* output,
                                        const int32_t* source, const int32_t* target,
                                        uint32_t half_pixel) {
    const size_t planes = (size_t)source[0] * (uint32_t)source[1];
    const double sx = half_pixel ? (double)source[3] / target[3]
        : target[3] > 1 ? (double)(source[3] - 1) / (target[3] - 1) : 0.0;
    const double sy = half_pixel ? (double)source[2] / target[2]
        : target[2] > 1 ? (double)(source[2] - 1) / (target[2] - 1) : 0.0;
    size_t p;
    for (p = 0u; p < planes; ++p) {
        int32_t y;
        for (y = 0; y < target[2]; ++y) {
            double py = half_pixel ? fmin(source[2] - 1.0, fmax(0.0, (y + 0.5) * sy - 0.5))
                : y == target[2] - 1 && y != 0 ? source[2] - 1 : y * sy;
            int32_t y0 = (int32_t)py;
            int32_t y1 = y0 + (y0 < source[2] - 1);
            float fy = (float)(py - y0);
            const float* top = input + (size_t)y0 * source[3];
            const float* bottom = input + (size_t)y1 * source[3];
            int32_t x;
            for (x = 0; x < target[3]; ++x) {
                double px = half_pixel ? fmin(source[3] - 1.0, fmax(0.0, (x + 0.5) * sx - 0.5))
                    : x == target[3] - 1 && x != 0 ? source[3] - 1 : x * sx;
                int32_t x0 = (int32_t)px;
                int32_t x1 = x0 + (x0 < source[3] - 1);
                float fx = (float)(px - x0);
                float a = top[x0] * (1.0f - fx) + top[x1] * fx;
                float b = bottom[x0] * (1.0f - fx) + bottom[x1] * fx;
                *output++ = a * (1.0f - fy) + b * fy;
            }
        }
        input += (size_t)source[2] * source[3];
    }
}

lw_status lw_scalar_pad_reflect_f32(const float* input, float* output, uint32_t rank,
                                    const int32_t* source, const int32_t* target,
                                    const int32_t* padding) {
    uint64_t output_count;
    uint64_t i;
    lw_status status = tensor_element_count(rank, target, &output_count);
    if (status != LW_STATUS_OK) return status;
    for (i = 0u; i < output_count; ++i) {
        uint64_t remaining = i;
        size_t index = 0u;
        size_t stride = 1u;
        uint32_t axis = rank;
        while (axis != 0u) {
            int64_t coordinate;
            --axis;
            coordinate = (int64_t)(remaining % (uint32_t)target[axis]) - padding[axis];
            remaining /= (uint32_t)target[axis];
            if (coordinate < 0) coordinate = -coordinate;
            else if (coordinate >= source[axis])
                coordinate = 2 * ((int64_t)source[axis] - 1) - coordinate;
            index += (size_t)coordinate * stride;
            stride *= (uint32_t)source[axis];
        }
        output[(size_t)i] = input[index];
    }
    return LW_STATUS_OK;
}
