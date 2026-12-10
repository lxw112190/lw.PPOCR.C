#include "session_internal.h"

/*
 * Static and input-dependent shape inference for the supported LWM operators.
 * Besides dimensions, this pass computes bounded tensor byte sizes consumed by
 * the workspace planner. It performs no numeric inference work.
 */
#include "lwm_read.h"
#include "operator_internal.h"

#include <limits.h>
#include <math.h>
#include <string.h>

static float read_f32(const uint8_t* bytes) {
    uint32_t bits = lwm_read_u32(bytes);
    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

static lw_status shape_fail(lw_error* error, const char* message) {
    lw_set_error(error, LW_STATUS_INVALID_SHAPE, message);
    return LW_STATUS_INVALID_SHAPE;
}

static uint32_t dtype_size(uint32_t dtype) {
    switch (dtype) {
    case LW_DTYPE_F32:
        return 4u;
    case LW_DTYPE_I32:
        return 4u;
    case LW_DTYPE_I64:
        return 8u;
    case LW_DTYPE_U8:
        return 1u;
    default:
        return 0u;
    }
}

static lw_status set_tensor_shape(lw_runtime_tensor* tensor, uint32_t dtype, uint32_t rank,
                                  const int32_t* dimensions, uint64_t max_tensor_size,
                                  lw_error* error) {
    uint64_t elements = 1u;
    uint32_t item_size = dtype_size(dtype);
    uint32_t i;
    if (item_size == 0u || rank > LW_MAX_DIMS) {
        return shape_fail(error, "unsupported resolved tensor dtype or rank");
    }
    if (tensor->dtype != dtype || tensor->rank != rank) {
        return shape_fail(error, "resolved tensor type or rank disagrees with the model");
    }
    for (i = 0u; i < rank; ++i) {
        int32_t expected = tensor->dimensions[i];
        int32_t resolved = dimensions[i];
        if (resolved <= 0 || (expected != -1 && expected != resolved)) {
            return shape_fail(error, "resolved tensor dimension disagrees with the model");
        }
        if (elements > UINT64_MAX / (uint32_t)resolved) {
            return shape_fail(error, "resolved tensor element count overflows");
        }
        elements *= (uint32_t)resolved;
    }
    if (elements > UINT64_MAX / item_size) {
        return shape_fail(error, "resolved tensor byte size overflows");
    }
    tensor->byte_size = elements * item_size;
    if (tensor->byte_size > max_tensor_size) {
        lw_set_error(error, LW_STATUS_MEMORY_LIMIT, "resolved tensor exceeds max_tensor_size");
        return LW_STATUS_MEMORY_LIMIT;
    }
    memset(tensor->dimensions, 0, sizeof(tensor->dimensions));
    if (rank != 0u) {
        memcpy(tensor->dimensions, dimensions, (size_t)rank * sizeof(dimensions[0]));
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

static int slice_bounds(int32_t dimension, int32_t start, int32_t end, int32_t step,
                        int32_t* length) {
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
    if (normalized_start < 0) normalized_start = 0;
    if (normalized_start > dimension) normalized_start = dimension;
    if (normalized_end < 0) normalized_end = 0;
    if (normalized_end > dimension) normalized_end = dimension;
    count = normalized_end <= normalized_start
                ? 0
                : (normalized_end - normalized_start + step - 1) / step;
    if (count <= 0 || count > INT32_MAX) return 0;
    *length = (int32_t)count;
    return 1;
}

static int broadcast_dimension(int32_t left, int32_t right, int32_t* output) {
    if (left == right) {
        *output = left;
        return 1;
    }
    if (left == 1) {
        *output = right;
        return 1;
    }
    if (right == 1) {
        *output = left;
        return 1;
    }
    return 0;
}

static lw_status broadcast_shape(const lw_runtime_tensor* left, const lw_runtime_tensor* right,
                                 uint32_t* output_rank, int32_t* output_dimensions,
                                 lw_error* error) {
    uint32_t rank = left->rank > right->rank ? left->rank : right->rank;
    uint32_t i;
    if (left->dtype != right->dtype) {
        return shape_fail(error, "elementwise input dtypes do not match");
    }
    for (i = 0u; i < rank; ++i) {
        int32_t left_dim = i < rank - left->rank ? 1 : left->dimensions[i - (rank - left->rank)];
        int32_t right_dim =
            i < rank - right->rank ? 1 : right->dimensions[i - (rank - right->rank)];
        if (!broadcast_dimension(left_dim, right_dim, &output_dimensions[i])) {
            return shape_fail(error, "elementwise input shapes cannot be broadcast");
        }
    }
    *output_rank = rank;
    return LW_STATUS_OK;
}

static int spatial_output(int32_t input, int32_t kernel, int32_t stride, int32_t dilation,
                          int32_t pad_before, int32_t pad_after, uint32_t ceil_mode,
                          int32_t* output) {
    int64_t effective;
    int64_t numerator;
    int64_t value;
    if (input <= 0 || kernel <= 0 || stride <= 0 || dilation <= 0 || pad_before < 0 ||
        pad_after < 0) {
        return 0;
    }
    effective = (int64_t)(kernel - 1) * dilation + 1;
    numerator = (int64_t)input + pad_before + pad_after - effective;
    if (numerator < 0) {
        return 0;
    }
    value = (numerator + (ceil_mode != 0u ? stride - 1 : 0)) / stride + 1;
    if (ceil_mode != 0u && (value - 1) * stride >= (int64_t)input + pad_before) {
        --value;
    }
    if (value <= 0 || value > INT32_MAX) {
        return 0;
    }
    *output = (int32_t)value;
    return 1;
}

static int transposed_spatial_output(int32_t input, int32_t kernel, int32_t stride,
                                     int32_t dilation, int32_t pad_before, int32_t pad_after,
                                     int32_t* output) {
    int64_t value;
    if (input <= 0 || kernel <= 0 || stride <= 0 || dilation <= 0 || pad_before < 0 ||
        pad_after < 0) {
        return 0;
    }
    value = (int64_t)(input - 1) * stride - pad_before - pad_after +
            (int64_t)(kernel - 1) * dilation + 1;
    if (value <= 0 || value > INT32_MAX) {
        return 0;
    }
    *output = (int32_t)value;
    return 1;
}

lw_status lw_resolve_import_node(lw_session* session, const uint8_t* node,
                                uint64_t max_tensor_size, lw_error* error) {
    const lw_model* model = session->model;
    uint16_t op = lwm_read_u16(node);
    uint16_t input_count = lwm_read_u16(node + 2);
    uint16_t output_count = lwm_read_u16(node + 4);
    uint64_t param_offset = lwm_read_u64(node + 56);
    const uint8_t* params = param_offset == 0u ? NULL : model->bytes + (size_t)param_offset;
    const lw_runtime_tensor* inputs[LWM_V0_MAX_NODE_INPUTS];
    lw_runtime_tensor* output;
    int32_t dimensions[LW_MAX_DIMS] = {0};
    uint32_t rank = 0u;
    uint32_t i;
    lw_status status;

    if (op == 31u) {
        uint32_t index;
        int64_t axis;
        uint32_t k;
        if (input_count != 1u || output_count != 2u)
            return shape_fail(error, "TopK arity mismatch");
        index = lwm_read_u32(node + 8u);
        axis = lwm_read_i32(params + 4u);
        rank = session->tensors[index].rank;
        if (axis < 0) axis += rank;
        k = lwm_read_u32(params + 8u);
        memcpy(dimensions, session->tensors[index].dimensions, sizeof(dimensions));
        if (session->tensors[index].dtype != LW_DTYPE_F32 || axis < 0 || axis >= rank ||
            k == 0u || k > (uint32_t)dimensions[axis])
            return shape_fail(error, "TopK axis or K is invalid");
        dimensions[axis] = (int32_t)k;
        status = set_tensor_shape(&session->tensors[lwm_read_u32(node + 40u)], LW_DTYPE_F32,
                                  rank, dimensions, max_tensor_size, error);
        if (status != LW_STATUS_OK) return status;
        return set_tensor_shape(&session->tensors[lwm_read_u32(node + 44u)], LW_DTYPE_I64,
                                rank, dimensions, max_tensor_size, error);
    }
    if (output_count != 1u) {
        return shape_fail(error, "current REC shape resolver requires one output per node");
    }
    for (i = 0u; i < input_count; ++i) {
        inputs[i] = &session->tensors[lwm_read_u32(node + 8u + i * 4u)];
    }
    output = &session->tensors[lwm_read_u32(node + 40)];

    if (op == 46u) {
        uint32_t count = lwm_read_u32(params + 4u), elements = 1u;
        rank = lwm_read_u16(params + 2u);
        if (rank > LW_MAX_DIMS || count > LW_MAX_DIMS || input_count > 1u)
            return shape_fail(error, "Invalid shape value tensor");
        for (i = 0u; i < rank; ++i) {
            dimensions[i] = lwm_read_i32(params + 8u + i * 4u);
            if (dimensions[i] <= 0 || (uint32_t)dimensions[i] > LW_MAX_DIMS / elements)
                return shape_fail(error, "Shape value tensor extent out of bounds");
            elements *= (uint32_t)dimensions[i];
        }
        if (elements != count) return shape_fail(error, "Shape value element count mismatch");
        for (i = 0u; i < count; ++i)
            if (params[104u+i] != 0u && (input_count != 1u || params[104u+i] > inputs[0]->rank))
                return shape_fail(error, "Shape value reference is invalid");
        return set_tensor_shape(output, LW_DTYPE_F32, rank, dimensions, max_tensor_size, error);
    }
    if (op == 2u || op == 3u || op == 4u || op == 22u || op == 24u) {
        if (input_count != 2u) {
            return shape_fail(error, "elementwise node has invalid arity");
        }
        status = broadcast_shape(inputs[0], inputs[1], &rank, dimensions, error);
        if (status != LW_STATUS_OK) {
            return status;
        }
    } else if (op == 50u) {
        uint32_t prefix, tuple, update_axis = 0u;
        if (input_count != 3u || inputs[0]->dtype != inputs[2]->dtype ||
            inputs[1]->dtype != LW_DTYPE_I64 || inputs[1]->rank == 0u)
            return shape_fail(error, "ScatterND inputs or types are invalid");
        rank = inputs[0]->rank;
        prefix = inputs[1]->rank - 1u;
        tuple = (uint32_t)inputs[1]->dimensions[prefix];
        if (tuple == 0u || tuple > rank || inputs[2]->rank != prefix + rank - tuple)
            return shape_fail(error, "ScatterND update rank is invalid");
        for (i = 0u; i < prefix; ++i)
            if (inputs[2]->dimensions[update_axis++] != inputs[1]->dimensions[i])
                return shape_fail(error, "ScatterND index and update extents differ");
        for (i = tuple; i < rank; ++i)
            if (inputs[2]->dimensions[update_axis++] != inputs[0]->dimensions[i])
                return shape_fail(error, "ScatterND slice and update extents differ");
        memcpy(dimensions, inputs[0]->dimensions, rank * sizeof(dimensions[0]));
    } else if (op == 49u) {
        if (input_count != 2u || inputs[0]->dtype != LW_DTYPE_I64 || inputs[1]->dtype != LW_DTYPE_I64)
            return shape_fail(error, "Mod requires two int64 inputs");
        status = broadcast_shape(inputs[0], inputs[1], &rank, dimensions, error);
        if (status != LW_STATUS_OK) return status;
    } else if (op == 47u) {
        if (input_count != 2u || inputs[0]->dtype != LW_DTYPE_F32 || inputs[1]->dtype != LW_DTYPE_F32 ||
            inputs[0]->rank != 3u || inputs[1]->rank != 3u ||
            inputs[0]->dimensions[2] != inputs[1]->dimensions[2] ||
            !broadcast_dimension(inputs[0]->dimensions[0], inputs[1]->dimensions[0], &dimensions[0]))
            return shape_fail(error, "Einsum batch or contraction dimensions are invalid");
        rank = 3u;
        dimensions[1] = inputs[0]->dimensions[1];
        dimensions[2] = inputs[1]->dimensions[1];
    } else if (op == LW_OP_ARGMAX) {
        uint32_t axis;
        uint32_t keep = lwm_read_u32(params + 8u);
        if (input_count != 1u || inputs[0]->dtype != LW_DTYPE_F32 ||
            !normalize_axis(lwm_read_i32(params + 4u), inputs[0]->rank, &axis))
            return shape_fail(error, "ArgMax input or axis is invalid");
        for (i = 0u; i < inputs[0]->rank; ++i) {
            if (i != axis) dimensions[rank++] = inputs[0]->dimensions[i];
            else if (keep != 0u) dimensions[rank++] = 1;
        }
        return set_tensor_shape(output, LW_DTYPE_I64, rank, dimensions, max_tensor_size, error);
    } else if (op == 42u || op == LW_OP_LESS || op == LW_OP_F32_MOD) {
        if (input_count != 2u || inputs[0]->dtype != LW_DTYPE_F32 || inputs[1]->dtype != LW_DTYPE_F32)
            return shape_fail(error, "Comparison or fmod requires two float inputs");
        status = broadcast_shape(inputs[0], inputs[1], &rank, dimensions, error);
        if (status != LW_STATUS_OK) return status;
        return set_tensor_shape(output, op == LW_OP_F32_MOD ? LW_DTYPE_F32 : LW_DTYPE_U8,
                                rank, dimensions, max_tensor_size, error);
    } else if (op == 43u || op == 44u || op == 45u || op == LW_OP_ABS || op == LW_OP_NEG) {
        if (input_count != (op == 45u ? 3u : 1u) || inputs[0]->dtype != LW_DTYPE_F32)
            return shape_fail(error, "Invalid float unary operator inputs");
        if (op == 45u && (inputs[1]->dtype != LW_DTYPE_F32 || inputs[2]->dtype != LW_DTYPE_F32 ||
                          inputs[1]->rank != 0u || inputs[2]->rank != 0u))
            return shape_fail(error, "Clip requires scalar float bounds");
        rank = inputs[0]->rank;
        memcpy(dimensions, inputs[0]->dimensions, rank * sizeof(dimensions[0]));
    } else if (op == 41u) {
        uint32_t batch = lwm_read_u32(params + 4u);
        uint32_t tuple;
        if (input_count != 2u || inputs[1]->dtype != LW_DTYPE_I64 ||
            batch >= inputs[0]->rank || batch >= inputs[1]->rank)
            return shape_fail(error, "GatherND arity or rank is invalid");
        tuple = (uint32_t)inputs[1]->dimensions[inputs[1]->rank - 1u];
        if (tuple == 0u || tuple > inputs[0]->rank - batch ||
            inputs[1]->rank - 1u + inputs[0]->rank - batch - tuple > LW_MAX_DIMS)
            return shape_fail(error, "GatherND index tuple width is invalid");
        for (i = 0u; i < batch; ++i)
            if (inputs[0]->dimensions[i] != inputs[1]->dimensions[i])
                return shape_fail(error, "GatherND batch extents differ");
        for (i = 0u; i + 1u < inputs[1]->rank; ++i) dimensions[rank++] = inputs[1]->dimensions[i];
        for (i = batch + tuple; i < inputs[0]->rank; ++i) dimensions[rank++] = inputs[0]->dimensions[i];
    } else if (op == 40u) {
        rank = lwm_read_u16(params + 2u);
        if (input_count == 0u || input_count > 2u || inputs[0]->rank != rank)
            return shape_fail(error, "Tile rank or arity mismatch");
        for (i = 0u; i < rank; ++i) {
            int32_t repeat = lwm_read_i32(params + 4u + i * 4u);
            if (repeat < 0) {
                uint32_t axis = (uint32_t)(-(int64_t)repeat);
                if (input_count != 2u || axis > inputs[1]->rank)
                    return shape_fail(error, "Tile shape reference is invalid");
                repeat = inputs[1]->dimensions[axis - 1u];
            }
            if (repeat <= 0 || inputs[0]->dimensions[i] > INT32_MAX / repeat)
                return shape_fail(error, "Tile extent outside supported bounds");
            dimensions[i] = inputs[0]->dimensions[i] * repeat;
        }
    } else if (op == 39u) {
        uint32_t axis = lwm_read_u16(params + 2u);
        int64_t start = lwm_read_i32(params + 4u);
        int64_t step = lwm_read_i32(params + 8u);
        int64_t limit = lwm_read_i32(params + 12u);
        int64_t distance, count;
        if (input_count != (axis == 0u ? 0u : 1u) || step == 0)
            return shape_fail(error, "Range controls are invalid");
        if (axis != 0u) {
            if (axis > inputs[0]->rank) return shape_fail(error, "Range axis is invalid");
            limit = inputs[0]->dimensions[axis - 1u];
        }
        distance = step > 0 ? limit - start : start - limit;
        if (step < 0) step = -step;
        count = distance > 0 ? (distance + step - 1) / step : 0;
        if (count == 0 || count > INT32_MAX)
            return shape_fail(error, "Range length outside supported bounds");
        dimensions[0] = (int32_t)count;
        return set_tensor_shape(output, LW_DTYPE_I64, 1u, dimensions, max_tensor_size, error);
    } else if (op == 35u) {
        lw_runtime_tensor condition;
        lw_runtime_tensor branches = {0};
        if (input_count != 3u || inputs[0]->dtype != LW_DTYPE_U8 ||
            inputs[1]->dtype != LW_DTYPE_F32 || inputs[2]->dtype != LW_DTYPE_F32)
            return shape_fail(error, "Where requires a boolean condition and float branches");
        branches.dtype = LW_DTYPE_F32;
        status = broadcast_shape(inputs[1], inputs[2], &branches.rank, branches.dimensions, error);
        if (status != LW_STATUS_OK) return status;
        condition = *inputs[0];
        condition.dtype = LW_DTYPE_F32;
        status = broadcast_shape(&condition, &branches, &rank, dimensions, error);
        if (status != LW_STATUS_OK) return status;
    } else if (op == 34u) {
        uint32_t to = lwm_read_u32(params + 4u);
        uint32_t dtype = to == 1u ? LW_DTYPE_F32 : to == 6u ? LW_DTYPE_I32 :
                         to == 7u ? LW_DTYPE_I64 : LW_DTYPE_U8;
        if (input_count != 1u || output->dtype != dtype)
            return shape_fail(error, "Cast output type mismatch");
        rank = inputs[0]->rank;
        memcpy(dimensions, inputs[0]->dimensions, rank * sizeof(dimensions[0]));
    } else if (op == 33u) {
        lw_runtime_tensor target = {0};
        if (input_count < 1u || input_count > 2u)
            return shape_fail(error, "Expand requires valid inputs");
        target.dtype = inputs[0]->dtype;
        target.rank = lwm_read_u16(params + 2u);
        for (i = 0u; i < target.rank; ++i) {
            int32_t extent = lwm_read_i32(params + 4u + i * 4u);
            if (extent == 0) {
                if (input_count != 2u || inputs[1]->rank != target.rank)
                    return shape_fail(error, "Expand shape reference rank mismatch");
                extent = inputs[1]->dimensions[i];
            }
            target.dimensions[i] = extent;
        }
        status = broadcast_shape(inputs[0], &target, &rank, dimensions, error);
        if (status != LW_STATUS_OK) return status;
    } else if (op == 32u) {
        int64_t axis = lwm_read_i32(params + 4u);
        if (input_count != 2u && input_count != 3u)
            return shape_fail(error, "LayerNormalization arity mismatch");
        rank = inputs[0]->rank;
        if (axis < 0) axis += rank;
        if (rank == 0u || axis != (int64_t)rank - 1 || inputs[0]->dtype != LW_DTYPE_F32)
            return shape_fail(error, "LayerNormalization requires the last float axis");
        for (i = 1u; i < input_count; ++i) {
            if (inputs[i]->dtype != LW_DTYPE_F32 || inputs[i]->rank != 1u ||
                inputs[i]->dimensions[0] != inputs[0]->dimensions[rank - 1u])
                return shape_fail(error, "LayerNormalization scale or bias shape mismatch");
        }
        memcpy(dimensions, inputs[0]->dimensions, sizeof(dimensions));
    } else if (op == 5u || op == 6u || op == 9u || op == 15u || op == 21u || op == 23u || op == 30u) {
        if (input_count != 1u) {
            return shape_fail(error, "unary node has invalid arity");
        }
        rank = inputs[0]->rank;
        memcpy(dimensions, inputs[0]->dimensions, sizeof(dimensions));
        if (op == 15u) {
            uint32_t axis;
            if (!normalize_axis(lwm_read_i32(params + 4), rank, &axis)) {
                return shape_fail(error, "Softmax axis is outside the input rank");
            }
        }
    } else if (op == 25u) {
        uint32_t slice_count = lwm_read_u16(params + 2u);
        int selected[LW_MAX_DIMS] = {0};
        if (input_count != 1u || slice_count == 0u || slice_count > inputs[0]->rank) {
            return shape_fail(error, "Slice has invalid arity or count");
        }
        rank = inputs[0]->rank;
        memcpy(dimensions, inputs[0]->dimensions, sizeof(dimensions));
        for (i = 0u; i < slice_count; ++i) {
            uint32_t axis;
            if (!normalize_axis(lwm_read_i32(params + 68u + i * 4u), rank, &axis) ||
                selected[axis] || !slice_bounds(inputs[0]->dimensions[axis],
                                                 lwm_read_i32(params + 4u + i * 4u),
                                                 lwm_read_i32(params + 36u + i * 4u),
                                                 lwm_read_i32(params + 100u + i * 4u),
                                                 &dimensions[axis])) {
                return shape_fail(error, "Slice bounds are invalid");
            }
            selected[axis] = 1;
        }
    } else if (op == 1u) {
        uint32_t group;
        if ((input_count != 2u && input_count != 3u) || inputs[0]->rank != 4u ||
            inputs[1]->rank != 4u) {
            return shape_fail(error, "Conv requires NCHW input and OIHW weight");
        }
        if (inputs[0]->dtype != inputs[1]->dtype ||
            (input_count == 3u && (inputs[2]->dtype != inputs[0]->dtype || inputs[2]->rank != 1u ||
                                   inputs[2]->dimensions[0] != inputs[1]->dimensions[0]))) {
            return shape_fail(error, "Conv weight or bias type/shape is inconsistent");
        }
        group = lwm_read_u32(params + 4);
        if ((uint64_t)inputs[1]->dimensions[1] * group != (uint32_t)inputs[0]->dimensions[1] ||
            inputs[1]->dimensions[2] != lwm_read_i32(params + 8) ||
            inputs[1]->dimensions[3] != lwm_read_i32(params + 12)) {
            return shape_fail(error, "Conv channel or kernel dimensions are inconsistent");
        }
        rank = 4u;
        dimensions[0] = inputs[0]->dimensions[0];
        dimensions[1] = inputs[1]->dimensions[0];
        if (!spatial_output(inputs[0]->dimensions[2], lwm_read_i32(params + 8),
                            lwm_read_i32(params + 16), lwm_read_i32(params + 24),
                            lwm_read_i32(params + 32), lwm_read_i32(params + 40), 0u,
                            &dimensions[2]) ||
            !spatial_output(inputs[0]->dimensions[3], lwm_read_i32(params + 12),
                            lwm_read_i32(params + 20), lwm_read_i32(params + 28),
                            lwm_read_i32(params + 36), lwm_read_i32(params + 44), 0u,
                            &dimensions[3])) {
            return shape_fail(error, "Conv output shape is invalid");
        }
    } else if (op == 7u) {
        if (input_count != 5u || inputs[0]->rank < 2u) {
            return shape_fail(error, "BatchNormalization has invalid input arity or rank");
        }
        for (i = 1u; i < 5u; ++i) {
            if (inputs[i]->dtype != inputs[0]->dtype || inputs[i]->rank != 1u ||
                inputs[i]->dimensions[0] != inputs[0]->dimensions[1]) {
                return shape_fail(error, "BatchNormalization parameter shape is invalid");
            }
        }
        rank = inputs[0]->rank;
        memcpy(dimensions, inputs[0]->dimensions, sizeof(dimensions));
    } else if (op == 8u || (op >= 36u && op <= 38u)) {
        uint32_t axes_count;
        uint32_t keepdims;
        int reduced[LW_MAX_DIMS] = {0};
        uint32_t output_index = 0u;
        if (input_count != 1u) {
            return shape_fail(error, "Reduction has invalid arity");
        }
        axes_count = lwm_read_u16(params + 2);
        keepdims = lwm_read_u32(params + 4);
        if (axes_count == 0u && lwm_read_u32(params + 8) != 0u) {
            rank = inputs[0]->rank;
            memcpy(dimensions, inputs[0]->dimensions, sizeof(dimensions));
        } else if (axes_count == 0u) {
            for (i = 0u; i < inputs[0]->rank; ++i) {
                reduced[i] = 1;
            }
        } else {
            for (i = 0u; i < axes_count; ++i) {
                uint32_t axis;
                if (!normalize_axis(lwm_read_i32(params + 12u + i * 4u), inputs[0]->rank, &axis) ||
                    reduced[axis]) {
                    return shape_fail(error, "Reduction axes are invalid or duplicated");
                }
                reduced[axis] = 1;
            }
        }
        for (i = 0u; i < inputs[0]->rank; ++i) {
            if (reduced[i]) {
                if (keepdims != 0u) {
                    dimensions[output_index++] = 1;
                }
            } else {
                dimensions[output_index++] = inputs[0]->dimensions[i];
            }
        }
        rank = output_index;
    } else if (op == 10u || op == 19u) {
        if (input_count != 1u || inputs[0]->rank != 4u) {
            return shape_fail(error, "pool operator requires one NCHW input");
        }
        rank = 4u;
        dimensions[0] = inputs[0]->dimensions[0];
        dimensions[1] = inputs[0]->dimensions[1];
        if (!spatial_output(inputs[0]->dimensions[2], lwm_read_i32(params + 8),
                            lwm_read_i32(params + 16), 1, lwm_read_i32(params + 24),
                            lwm_read_i32(params + 32), lwm_read_u32(params + 40), &dimensions[2]) ||
            !spatial_output(inputs[0]->dimensions[3], lwm_read_i32(params + 12),
                            lwm_read_i32(params + 20), 1, lwm_read_i32(params + 28),
                            lwm_read_i32(params + 36), lwm_read_u32(params + 40), &dimensions[3])) {
            return shape_fail(error, "pool output shape is invalid");
        }
    } else if (op == 11u) {
        uint32_t axes_count;
        int squeezed[LW_MAX_DIMS] = {0};
        uint32_t output_index = 0u;
        if (input_count != 1u) {
            return shape_fail(error, "Squeeze has invalid arity");
        }
        axes_count = lwm_read_u16(params + 2);
        if (axes_count == 0u) {
            for (i = 0u; i < inputs[0]->rank; ++i) {
                squeezed[i] = inputs[0]->dimensions[i] == 1;
            }
        } else {
            for (i = 0u; i < axes_count; ++i) {
                uint32_t axis;
                if (!normalize_axis(lwm_read_i32(params + 4u + i * 4u), inputs[0]->rank, &axis) ||
                    squeezed[axis] || inputs[0]->dimensions[axis] != 1) {
                    return shape_fail(
                        error, "Squeeze axes are invalid, duplicated, or not unit dimensions");
                }
                squeezed[axis] = 1;
            }
        }
        for (i = 0u; i < inputs[0]->rank; ++i) {
            if (!squeezed[i]) {
                dimensions[output_index++] = inputs[0]->dimensions[i];
            }
        }
        rank = output_index;
    } else if (op == 13u) {
        uint32_t axes_count;
        uint32_t output_rank;
        int inserted[LW_MAX_DIMS] = {0};
        uint32_t input_index = 0u;
        if (input_count != 1u) {
            return shape_fail(error, "Unsqueeze has invalid arity");
        }
        axes_count = lwm_read_u16(params + 2);
        output_rank = inputs[0]->rank + axes_count;
        if (output_rank > LW_MAX_DIMS) {
            return shape_fail(error, "Unsqueeze output rank exceeds the runtime limit");
        }
        for (i = 0u; i < axes_count; ++i) {
            uint32_t axis;
            if (!normalize_axis(lwm_read_i32(params + 4u + i * 4u), output_rank, &axis) ||
                inserted[axis]) {
                return shape_fail(error, "Unsqueeze axes are invalid or duplicated");
            }
            inserted[axis] = 1;
        }
        for (i = 0u; i < output_rank; ++i) {
            dimensions[i] = inserted[i] ? 1 : inputs[0]->dimensions[input_index++];
        }
        rank = output_rank;
    } else if (op == 12u) {
        uint32_t perm_count;
        int used[LW_MAX_DIMS] = {0};
        if (input_count != 1u) {
            return shape_fail(error, "Transpose has invalid arity");
        }
        perm_count = lwm_read_u16(params + 2);
        if (perm_count != inputs[0]->rank) {
            return shape_fail(error, "Transpose perm length disagrees with input rank");
        }
        rank = inputs[0]->rank;
        for (i = 0u; i < rank; ++i) {
            int32_t axis_value = lwm_read_i32(params + 4u + i * 4u);
            if (axis_value < 0 || (uint32_t)axis_value >= rank || used[axis_value]) {
                return shape_fail(error, "Transpose perm is invalid or duplicated");
            }
            used[axis_value] = 1;
            dimensions[i] = inputs[0]->dimensions[axis_value];
        }
    } else if (op == 14u) {
        uint32_t batch_rank;
        uint32_t left_offset;
        uint32_t right_offset;
        if (input_count != 2u || inputs[0]->dtype != inputs[1]->dtype || inputs[0]->rank < 2u ||
            inputs[1]->rank < 2u) {
            return shape_fail(error, "MatMul currently requires inputs with rank at least two");
        }
        if (inputs[0]->dimensions[inputs[0]->rank - 1u] !=
            inputs[1]->dimensions[inputs[1]->rank - 2u]) {
            return shape_fail(error, "MatMul inner dimensions do not match");
        }
        batch_rank = (inputs[0]->rank - 2u) > (inputs[1]->rank - 2u) ? inputs[0]->rank - 2u
                                                                     : inputs[1]->rank - 2u;
        rank = batch_rank + 2u;
        left_offset = batch_rank - (inputs[0]->rank - 2u);
        right_offset = batch_rank - (inputs[1]->rank - 2u);
        for (i = 0u; i < batch_rank; ++i) {
            int32_t left_dim = i < left_offset ? 1 : inputs[0]->dimensions[i - left_offset];
            int32_t right_dim = i < right_offset ? 1 : inputs[1]->dimensions[i - right_offset];
            if (!broadcast_dimension(left_dim, right_dim, &dimensions[i])) {
                return shape_fail(error, "MatMul batch dimensions cannot be broadcast");
            }
        }
        dimensions[batch_rank] = inputs[0]->dimensions[inputs[0]->rank - 2u];
        dimensions[batch_rank + 1u] = inputs[1]->dimensions[inputs[1]->rank - 1u];
    } else if (op == 16u) {
        uint64_t input_elements = 1u;
        uint64_t output_elements = 1u;
        int32_t unknown_dimension = -1;
        if (input_count != 1u || output->rank > LW_MAX_DIMS) {
            return shape_fail(error, "Reshape has invalid arity or output rank");
        }
        rank = output->rank;
        memcpy(dimensions, output->dimensions, sizeof(dimensions));
        for (i = 0u; i < inputs[0]->rank; ++i) {
            if (inputs[0]->dimensions[i] <= 0 ||
                input_elements > UINT64_MAX / (uint32_t)inputs[0]->dimensions[i]) {
                return shape_fail(error, "Reshape input element count is invalid");
            }
            input_elements *= (uint32_t)inputs[0]->dimensions[i];
        }
        for (i = 0u; i < rank; ++i) {
            if (dimensions[i] == -1) {
                if (unknown_dimension != -1) {
                    return shape_fail(error, "Reshape has more than one unresolved dimension");
                }
                unknown_dimension = (int32_t)i;
                continue;
            }
            if (dimensions[i] <= 0 || output_elements > UINT64_MAX / (uint32_t)dimensions[i]) {
                return shape_fail(error, "Reshape output element count is invalid");
            }
            output_elements *= (uint32_t)dimensions[i];
        }
        if (unknown_dimension != -1) {
            if (output_elements == 0u || input_elements % output_elements != 0u ||
                input_elements / output_elements > INT32_MAX) {
                return shape_fail(error, "Reshape unresolved dimension is invalid");
            }
            dimensions[unknown_dimension] = (int32_t)(input_elements / output_elements);
            output_elements = input_elements;
        }
        if (input_elements != output_elements) {
            return shape_fail(error, "Reshape changes the tensor element count");
        }
    } else if (op == 17u) {
        uint32_t axis;
        int64_t axis_total = 0;
        if (input_count == 0u ||
            !normalize_axis(lwm_read_i32(params + 4), inputs[0]->rank, &axis)) {
            return shape_fail(error, "Concat has invalid arity or axis");
        }
        rank = inputs[0]->rank;
        memcpy(dimensions, inputs[0]->dimensions, sizeof(dimensions));
        for (i = 0u; i < input_count; ++i) {
            uint32_t dimension;
            if (inputs[i]->dtype != inputs[0]->dtype || inputs[i]->rank != rank) {
                return shape_fail(error, "Concat input types or ranks do not match");
            }
            for (dimension = 0u; dimension < rank; ++dimension) {
                if (dimension != axis &&
                    inputs[i]->dimensions[dimension] != dimensions[dimension]) {
                    return shape_fail(error, "Concat non-axis dimensions do not match");
                }
            }
            axis_total += inputs[i]->dimensions[axis];
        }
        if (axis_total <= 0 || axis_total > INT32_MAX) {
            return shape_fail(error, "Concat axis dimension overflows");
        }
        dimensions[axis] = (int32_t)axis_total;
    } else if (op == 18u) {
        uint32_t group;
        uint64_t output_channels;
        if ((input_count != 2u && input_count != 3u) || inputs[0]->rank != 4u ||
            inputs[1]->rank != 4u || inputs[0]->dtype != inputs[1]->dtype) {
            return shape_fail(error, "ConvTranspose requires NCHW input and IOHW weight");
        }
        group = lwm_read_u32(params + 4);
        output_channels = (uint64_t)(uint32_t)inputs[1]->dimensions[1] * group;
        rank = 4u;
        dimensions[0] = inputs[0]->dimensions[0];
        if (group == 0u || group > (uint32_t)inputs[0]->dimensions[1] ||
            output_channels > INT32_MAX || (uint32_t)inputs[0]->dimensions[1] % group != 0u ||
            inputs[1]->dimensions[0] != inputs[0]->dimensions[1] ||
            inputs[1]->dimensions[2] != lwm_read_i32(params + 8) ||
            inputs[1]->dimensions[3] != lwm_read_i32(params + 12) ||
            (input_count == 3u && (inputs[2]->dtype != inputs[0]->dtype || inputs[2]->rank != 1u ||
                                   inputs[2]->dimensions[0] != (int32_t)output_channels)) ||
            !transposed_spatial_output(inputs[0]->dimensions[2], lwm_read_i32(params + 8),
                                       lwm_read_i32(params + 16), lwm_read_i32(params + 24),
                                       lwm_read_i32(params + 32), lwm_read_i32(params + 40),
                                       &dimensions[2]) ||
            !transposed_spatial_output(inputs[0]->dimensions[3], lwm_read_i32(params + 12),
                                       lwm_read_i32(params + 20), lwm_read_i32(params + 28),
                                       lwm_read_i32(params + 36), lwm_read_i32(params + 44),
                                       &dimensions[3])) {
            return shape_fail(error, "ConvTranspose channel, kernel, or output shape is invalid");
        }
        dimensions[1] = (int32_t)output_channels;
    } else if (op == 28u) {
        rank = lwm_read_u16(params + 2u);
        if (input_count != 1u || inputs[0]->rank != rank || inputs[0]->dtype != LW_DTYPE_F32)
            return shape_fail(error, "reflect Pad requires rank-matched float input");
        for (i = 0u; i < rank; ++i) {
            int32_t before = lwm_read_i32(params + 8u + i * 4u);
            int32_t after = lwm_read_i32(params + 8u + (rank + i) * 4u);
            int32_t size = inputs[0]->dimensions[i];
            int64_t extent = (int64_t)size + before + after;
            if (before >= size || after >= size || extent > INT32_MAX)
                return shape_fail(error, "reflect Pad extent exceeds input dimension");
            dimensions[i] = (int32_t)extent;
        }
    } else if (op == 29u) {
        if (input_count != 2u || inputs[0]->dtype != LW_DTYPE_F32 ||
            inputs[1]->dtype != LW_DTYPE_F32 || inputs[1]->rank > inputs[0]->rank)
            return shape_fail(error, "PRelu requires float inputs with a broadcastable slope");
        status = broadcast_shape(inputs[0], inputs[1], &rank, dimensions, error);
        if (status != LW_STATUS_OK) return status;
        for (i = 0u; i < rank; ++i)
            if (dimensions[i] != inputs[0]->dimensions[i])
                return shape_fail(error, "PRelu slope cannot expand the input");
    } else if (op == 27u) {
        int32_t height = lwm_read_i32(params + 4u);
        int32_t width = lwm_read_i32(params + 8u);
        uint32_t mode = lwm_read_u32(params + 12u);
        uint32_t reference = height == 0 || width == 0;
        if (input_count != 1u + reference || inputs[0]->rank != 4u ||
            inputs[0]->dtype != LW_DTYPE_F32 || (reference && inputs[1]->rank != 4u))
            return shape_fail(error, "linear Resize requires NCHW spatial sizes");
        rank = 4u;
        dimensions[0] = inputs[0]->dimensions[0];
        dimensions[1] = inputs[0]->dimensions[1];
        dimensions[2] = height == 0 ? inputs[1]->dimensions[2] : height;
        dimensions[3] = width == 0 ? inputs[1]->dimensions[3] : width;
        if (mode == 3u) {
            int64_t h = (int64_t)height * inputs[0]->dimensions[2];
            int64_t w = (int64_t)width * inputs[0]->dimensions[3];
            if (h <= 0 || w <= 0 || h > INT32_MAX || w > INT32_MAX)
                return shape_fail(error, "linear Resize scaled dimension is invalid");
            dimensions[2] = (int32_t)h;
            dimensions[3] = (int32_t)w;
        }
    } else if (op == 26u) {
        if (input_count != 2u || inputs[0]->rank != 4u || inputs[1]->rank != 4u ||
            inputs[0]->dtype != LW_DTYPE_F32 || inputs[1]->dtype != LW_DTYPE_F32 ||
            inputs[1]->dimensions[0] != inputs[0]->dimensions[0] ||
            inputs[1]->dimensions[3] != 2)
            return shape_fail(error, "GridSample requires NCHW input and matching NHW2 grid");
        rank = 4u;
        dimensions[0] = inputs[0]->dimensions[0];
        dimensions[1] = inputs[0]->dimensions[1];
        dimensions[2] = inputs[1]->dimensions[1];
        dimensions[3] = inputs[1]->dimensions[2];
    } else if (op == 20u) {
        uint32_t scale_count = lwm_read_u16(params + 2);
        if (input_count != 1u || scale_count != inputs[0]->rank) {
            return shape_fail(error, "Resize scale count does not match the input rank");
        }
        rank = inputs[0]->rank;
        for (i = 0u; i < rank; ++i) {
            float scale = read_f32(params + 4u + i * 4u);
            double value = floor((double)inputs[0]->dimensions[i] * scale);
            if (!isfinite(scale) || scale <= 0.0f || value <= 0.0 || value > INT32_MAX) {
                return shape_fail(error, "Resize scale produces an invalid output dimension");
            }
            dimensions[i] = (int32_t)value;
        }
    } else {
        lw_set_error(error, LW_STATUS_UNSUPPORTED,
                     "shape resolver encountered an unsupported operator");
        return LW_STATUS_UNSUPPORTED;
    }
    return set_tensor_shape(output, op == 35u ? LW_DTYPE_F32 : op == 34u ? output->dtype : inputs[0]->dtype, rank,
                            dimensions, max_tensor_size, error);
}

lw_status lw_resolve_shapes(lw_session* session, uint64_t max_tensor_size, lw_error* error) {
    const lw_model* model = session->model;
    uint32_t i;
    for (i = 0u; i < model->info.node_count; ++i) {
        const uint8_t* node =
            model->bytes + (size_t)model->node_offset + (size_t)i * LWM_V0_NODE_SIZE;
        lw_status status = lw_resolve_import_node(session, node, max_tensor_size, error);
        if (status != LW_STATUS_OK) {
            return status;
        }
    }
    return LW_STATUS_OK;
}
