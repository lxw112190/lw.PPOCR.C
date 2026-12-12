#include "executor_internal.h"

/*
 * Small graph interpreter for the operator subset emitted by the converter.
 * Constants point into validated model bytes; intermediate tensors point into
 * the preplanned workspace. Dispatch must stay allocation-free during a run.
 */

#include "lwm_read.h"
#include "ctc_head_parallel_internal.h"
#include "packed_conv_internal.h"
#include "packed_conv3x3_internal.h"
#include "parallel_internal.h"
#include "scalar_kernels.h"
#include "session_internal.h"
#include "cpu_features.h"
#include "simd_kernels.h"
#include "operator_internal.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

#define LW_PARALLEL_CONV_MIN_MULTIPLY_ADDS UINT64_C(8000000)
#define LW_PARALLEL_CONV_TRANSPOSE_MIN_MULTIPLY_ADDS UINT64_C(8000000)



static float read_f32(const uint8_t* bytes) {
    uint32_t bits = lwm_read_u32(bytes);
    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

static uint64_t tensor_element_count(const lw_runtime_tensor* tensor) {
    return tensor->byte_size / sizeof(float);
}
static void profile_layout_candidate_nodes(lw_execution_profile* profile,
                                           const lw_session* session, uint32_t node_limit) {
    const lw_model* model;
    uint32_t node_index;
    if (profile == NULL || session == NULL || session->model == NULL ||
        profile->layout_analysis_runs != 0u) {
        return;
    }
    model = session->model;
    if (node_limit > model->info.node_count) {
        node_limit = model->info.node_count;
    }
    for (node_index = 0u; node_index < node_limit; ++node_index) {
        const uint8_t* node =
            model->bytes + (size_t)model->node_offset + (size_t)node_index * LWM_V0_NODE_SIZE;
        uint16_t operation = lwm_read_u16(node);
        uint16_t input_count = lwm_read_u16(node + 2u);
        uint32_t input_index;
        uint32_t output_index;
        const lw_runtime_tensor* input_tensor;
        const lw_runtime_tensor* output_tensor;
        uint32_t groups;
        uint64_t param_offset;
        const uint8_t* params;
        if (operation != LW_OP_CONV || input_count < 2u) {
            continue;
        }
        input_index = lwm_read_u32(node + 8u);
        output_index = lwm_read_u32(node + 40u);
        if (input_index >= session->model->info.tensor_count || output_index >= session->model->info.tensor_count) {
            continue;
        }
        input_tensor = &session->tensors[input_index];
        output_tensor = &session->tensors[output_index];
        param_offset = lwm_read_u64(node + 56u);
        if (param_offset == 0u || param_offset > model->byte_count - 8u) {
            continue;
        }
        params = model->bytes + (size_t)param_offset;
        groups = lwm_read_u32(params + 4u);
        /* Conservative eligibility: batch-one rank-4, group-one Conv. The
         * current executor still selects NCHW, so every candidate is a
         * measured fallback until a verified NHWC kernel is added. */
        if (input_tensor->rank != 4u || output_tensor->rank != 4u ||
            input_tensor->dimensions[0] != 1 || output_tensor->dimensions[0] != 1 ||
            groups != 1u) {
            continue;
        }
        if (profile->layout_candidate_nodes != UINT64_MAX) {
            ++profile->layout_candidate_nodes;
        }
        if (profile->layout_fallback_nodes != UINT64_MAX) {
            ++profile->layout_fallback_nodes;
        }
    }
    profile->layout_analysis_runs = 1u;
}

static void profile_add_layout_value(uint64_t* destination, uint64_t value) {
    if (destination != NULL && *destination <= UINT64_MAX - value) {
        *destination += value;
    } else if (destination != NULL) {
        *destination = UINT64_MAX;
    }
}
static const float* tensor_input_data(const lw_session* session, uint32_t tensor_index,
                                      uint32_t graph_input_index, const float* graph_input) {
    const lw_runtime_tensor* tensor = &session->tensors[tensor_index];
    const lw_model* model = session->model;
    if (tensor_index == graph_input_index) {
        return graph_input;
    }
    if (session->bound_graph_inputs != NULL && (tensor->flags & LWM_V0_TENSOR_FLAG_INPUT) != 0u) {
        uint32_t i;
        for (i = 0u; i < model->info.input_count; ++i)
            if (tensor_index == lwm_read_u32(model->bytes + (size_t)model->input_offset + i * 4u))
                return session->bound_graph_inputs[i];
    }
    if ((tensor->flags & LWM_V0_TENSOR_FLAG_CONSTANT) != 0u) {
        /* Constant payloads are zero-copy views into immutable model bytes. */
        const uint8_t* disk =
            model->bytes + (size_t)model->tensor_offset + (size_t)tensor_index * LWM_V0_TENSOR_SIZE;
        uint64_t data_offset = lwm_read_u64(disk + 48);
        return (const float*)(const void*)(model->bytes + (size_t)data_offset);
    }
    if (tensor->workspace_offset == UINT64_MAX) {
        return NULL;
    }
    return (const float*)(const void*)(session->workspace + (size_t)tensor->workspace_offset);
}

static float* tensor_output_data(lw_session* session, uint32_t tensor_index) {
    const lw_runtime_tensor* tensor = &session->tensors[tensor_index];
    if (tensor->workspace_offset == UINT64_MAX) {
        return NULL;
    }
    return (float*)(void*)(session->workspace + (size_t)tensor->workspace_offset);
}

typedef struct lw_parallel_conv_context {
    const float* input;
    const float* weights;
    const float* bias;
    float* output;
    int32_t input_dimensions[4];
    int32_t weight_dimensions[4];
    int32_t output_dimensions[4];
    int32_t kernel[2];
    int32_t strides[2];
    int32_t dilations[2];
    int32_t pads[4];
    uint32_t groups;
    uint32_t packed;
    uint32_t slice_channels;
    size_t spatial_tiles;
    lw_packed_conv1x1_kernel_fn conv1x1_kernel;
    lw_packed_conv3x3_kernel_fn conv3x3_kernel;
    lw_status statuses[LW_PARALLEL_MAX_WORKERS];
} lw_parallel_conv_context;

typedef struct lw_parallel_conv_transpose_context {
    const float* input;
    const float* weights;
    const float* bias;
    float* output;
    int32_t input_dimensions[4];
    int32_t weight_dimensions[4];
    int32_t output_dimensions[4];
    int32_t kernel[2];
    int32_t strides[2];
    int32_t dilations[2];
    int32_t pads[4];
    uint32_t groups;
    uint32_t bias_count;
    lw_simd_level simd_level;
} lw_parallel_conv_transpose_context;

static uint64_t multiply_saturated(uint64_t left, uint64_t right) {
    return right != 0u && left > UINT64_MAX / right ? UINT64_MAX : left * right;
}

static uint32_t parallel_conv_worker_count(uint32_t worker_cap,
                                           const lw_parallel_conv_context* context) {
    uint32_t output_channels = (uint32_t)context->output_dimensions[1];
    uint32_t maximum_workers;
    uint64_t work;
    int depthwise;
    if (worker_cap <= 1u || context->input_dimensions[0] != 1 ||
        context->output_dimensions[0] != 1 || output_channels == 0u) {
        return 1u;
    }
    depthwise = context->groups == (uint32_t)context->input_dimensions[1] &&
                context->groups == output_channels && context->weight_dimensions[1] == 1;
    if (context->groups != 1u && !depthwise) {
        return 1u;
    }
    if (context->packed != 0u && output_channels % context->slice_channels != 0u) {
        return 1u;
    }
    if (context->spatial_tiles != 0u) {
        maximum_workers = context->spatial_tiles < worker_cap
                              ? (uint32_t)context->spatial_tiles
                              : worker_cap;
    } else {
        maximum_workers = (output_channels + context->slice_channels - 1u) /
                          context->slice_channels;
    }
    if (maximum_workers > worker_cap) {
        maximum_workers = worker_cap;
    }
    if (maximum_workers < 2u) {
        return 1u;
    }
    work = multiply_saturated(output_channels, (uint32_t)context->output_dimensions[2]);
    work = multiply_saturated(work, (uint32_t)context->output_dimensions[3]);
    work = multiply_saturated(work, (uint32_t)context->weight_dimensions[1]);
    work = multiply_saturated(work, (uint32_t)context->kernel[0]);
    work = multiply_saturated(work, (uint32_t)context->kernel[1]);
    return work >= LW_PARALLEL_CONV_MIN_MULTIPLY_ADDS ? maximum_workers : 1u;
}

static void execute_parallel_conv_slice(void* opaque, uint32_t worker_index,
                                        uint32_t worker_count) {
    lw_parallel_conv_context* context = (lw_parallel_conv_context*)opaque;
    if (context->spatial_tiles != 0u) {
        const size_t begin = context->spatial_tiles * worker_index / worker_count;
        const size_t end = context->spatial_tiles * (worker_index + 1u) / worker_count;
        if (context->packed == LW_PREPARED_CONSTANT_NEON_SPATIAL_PACKED4) {
            lw_neon_spatial_conv_rows_f32(
                context->input, context->weights, context->bias, context->output,
                context->input_dimensions, context->output_dimensions,
                (uint32_t)context->kernel[0], (uint32_t)context->strides[0],
                (uint32_t)begin, (uint32_t)end);
            context->statuses[worker_index] = LW_STATUS_OK;
            return;
        }
        const size_t plane = (size_t)context->input_dimensions[2] *
                             (size_t)context->input_dimensions[3];
        lw_neon_packed_conv1x1_tiles_f32(
            context->input, context->weights, context->bias, context->output, plane,
            (uint32_t)context->input_dimensions[1], (uint32_t)context->output_dimensions[1],
            begin, end);
        context->statuses[worker_index] = LW_STATUS_OK;
        return;
    }
    uint32_t output_channels = (uint32_t)context->output_dimensions[1];
    uint32_t item_size = context->slice_channels;
    uint32_t item_count = (output_channels + item_size - 1u) / item_size;
    uint32_t channel_begin =
        (uint32_t)(((uint64_t)item_count * worker_index) / worker_count) * item_size;
    uint32_t channel_end =
        (uint32_t)(((uint64_t)item_count * (worker_index + 1u)) / worker_count) * item_size;
    uint32_t channel_count = (channel_end < output_channels ? channel_end : output_channels) -
                             channel_begin;
    uint64_t input_plane =
        (uint64_t)(uint32_t)context->input_dimensions[2] * (uint32_t)context->input_dimensions[3];
    uint64_t output_plane =
        (uint64_t)(uint32_t)context->output_dimensions[2] * (uint32_t)context->output_dimensions[3];
    uint64_t kernel_plane = (uint64_t)(uint32_t)context->kernel[0] * (uint32_t)context->kernel[1];
    int32_t input_dimensions[4];
    int32_t weight_dimensions[4];
    int32_t output_dimensions[4];
    const float* input = context->input;
    const float* weights;
    const float* bias = context->bias == NULL ? NULL : context->bias + channel_begin;
    float* output = context->output + (size_t)((uint64_t)channel_begin * output_plane);
    uint32_t groups = context->groups;
    memcpy(input_dimensions, context->input_dimensions, sizeof(input_dimensions));
    memcpy(weight_dimensions, context->weight_dimensions, sizeof(weight_dimensions));
    memcpy(output_dimensions, context->output_dimensions, sizeof(output_dimensions));
    output_dimensions[1] = (int32_t)channel_count;
    weight_dimensions[0] = (int32_t)channel_count;
    if (context->packed == LW_PREPARED_CONSTANT_CONV1X1_PACKED4) {
        if (context->conv1x1_kernel != NULL) {
            uint32_t input_channels = (uint32_t)input_dimensions[1];
            weights = context->weights + (size_t)((uint64_t)channel_begin * input_channels);
            context->conv1x1_kernel(input, weights, bias, output, input_dimensions, output_dimensions);
            context->statuses[worker_index] = LW_STATUS_OK;
            return;
        }
        uint32_t input_channels = (uint32_t)input_dimensions[1];
        weights = context->weights + (size_t)((uint64_t)channel_begin * input_channels);
        lw_packed_conv1x1_f32(input, weights, bias, output, input_dimensions, output_dimensions);
        context->statuses[worker_index] = LW_STATUS_OK;
        return;
    }
    if (context->packed == LW_PREPARED_CONSTANT_CONV3X3_STRIDE2_PACKED8) {
        const uint32_t input_channels = (uint32_t)input_dimensions[1];
        weights = context->weights +
                  (size_t)((uint64_t)channel_begin * input_channels * 9u);
        if (context->conv3x3_kernel != NULL) {
            context->conv3x3_kernel(input, weights, bias, output, input_dimensions,
                                    output_dimensions);
            context->statuses[worker_index] = LW_STATUS_OK;
            return;
        }
        lw_packed_conv3x3_stride2_pad1_f32(
            input, weights, bias, output, input_dimensions, output_dimensions);
        context->statuses[worker_index] = LW_STATUS_OK;
        return;
    }
    if (groups == 1u) {
        weights = context->weights +
                  (size_t)((uint64_t)channel_begin * (uint32_t)weight_dimensions[1] * kernel_plane);
    } else {
        input += (size_t)((uint64_t)channel_begin * input_plane);
        weights = context->weights + (size_t)((uint64_t)channel_begin * kernel_plane);
        input_dimensions[1] = (int32_t)channel_count;
        groups = channel_count;
    }
    context->statuses[worker_index] = lw_scalar_conv2d_f32(
        input, weights, bias, bias == NULL ? 0u : channel_count, output, input_dimensions,
        weight_dimensions, output_dimensions, context->kernel, context->strides, context->dilations,
        context->pads, groups);
}

static lw_status dispatch_parallel_conv(lw_session* session, const float* input,
                                        const float* weights, const float* bias, float* output,
                                        const int32_t input_dimensions[4],
                                        const int32_t weight_dimensions[4],
                                        const int32_t output_dimensions[4], const int32_t kernel[2],
                                        const int32_t strides[2], const int32_t dilations[2],
                                        const int32_t pads[4], uint32_t groups, uint32_t packed,
                                        lw_packed_conv1x1_kernel_fn conv1x1_kernel,
                                        lw_packed_conv3x3_kernel_fn conv3x3_kernel,
                                        lw_execution_profile* profile) {
    lw_parallel_conv_context context;
    uint32_t worker_cap;
    lw_thread_pool* pool = lw_session_execution_pool(session, &worker_cap);
    uint32_t worker_count;
    uint32_t worker_index;
    memset(&context, 0, sizeof(context));
    context.input = input;
    context.weights = weights;
    context.bias = bias;
    context.output = output;
    memcpy(context.input_dimensions, input_dimensions, sizeof(context.input_dimensions));
    memcpy(context.weight_dimensions, weight_dimensions, sizeof(context.weight_dimensions));
    memcpy(context.output_dimensions, output_dimensions, sizeof(context.output_dimensions));
    memcpy(context.kernel, kernel, sizeof(context.kernel));
    memcpy(context.strides, strides, sizeof(context.strides));
    memcpy(context.dilations, dilations, sizeof(context.dilations));
    memcpy(context.pads, pads, sizeof(context.pads));
    context.groups = groups;
    context.packed = packed;
    context.slice_channels = 1u;
    if (packed == LW_PREPARED_CONSTANT_CONV3X3_STRIDE2_PACKED8) {
        context.slice_channels = LW_PACKED_CONV3X3_STRIDE2_OUTPUT_TILE;
    } else if (packed == LW_PREPARED_CONSTANT_CONV1X1_PACKED4 ||
               packed == LW_PREPARED_CONSTANT_NEON_SPATIAL_PACKED4) {
        context.slice_channels = LW_PACKED_CONV1X1_OUTPUT_TILE;
    }
    if (lw_simd_level_is_neon(session->cpu.simd)) {
        if (packed == LW_PREPARED_CONSTANT_CONV1X1_PACKED4) {
            context.spatial_tiles =
                lw_neon_packed_conv1x1_spatial_tiles(input_dimensions, output_dimensions);
        } else if (packed == LW_PREPARED_CONSTANT_NEON_SPATIAL_PACKED4) {
            context.spatial_tiles = (size_t)output_dimensions[2];
        }
        if (packed == 0u && groups == 1u && kernel[0] == 3 && kernel[1] == 3 &&
            strides[0] == 2 && strides[1] == 2) {
            /* Preserve the two-output kernel when the dispatcher splits channels. */
            context.slice_channels = 2u;
        }
    }
    context.conv1x1_kernel = conv1x1_kernel;
    context.conv3x3_kernel = conv3x3_kernel;
    worker_count = parallel_conv_worker_count(worker_cap, &context);
    if (profile != NULL && worker_count < LW_EXECUTION_PROFILE_THREAD_HISTOGRAM_CAPACITY &&
        profile->conv_thread_histogram[worker_count] != UINT64_MAX) {
        ++profile->conv_thread_histogram[worker_count];
    }
    if (worker_count <= 1u) {
        return LW_STATUS_UNSUPPORTED;
    }
    lw_thread_pool_run(pool, worker_count, execute_parallel_conv_slice, &context);
    for (worker_index = 0u; worker_index < worker_count; ++worker_index) {
        if (context.statuses[worker_index] != LW_STATUS_OK) {
            return context.statuses[worker_index];
        }
    }
    return LW_STATUS_OK;
}

static uint32_t parallel_conv_transpose_worker_count(
    const lw_session* session, const lw_parallel_conv_transpose_context* context) {
    uint32_t maximum_workers;
    uint32_t output_channels;
    uint64_t work;
    if (session->intra_op_thread_count <= 1u || context->groups != 1u ||
        context->input_dimensions[0] != 1 || context->output_dimensions[0] != 1 ||
        context->kernel[0] != 2 || context->kernel[1] != 2 || context->strides[0] != 2 ||
        context->strides[1] != 2 || context->dilations[0] != 1 ||
        context->dilations[1] != 1 || context->pads[0] != 0 || context->pads[1] != 0 ||
        context->pads[2] != 0 || context->pads[3] != 0 ||
        context->weight_dimensions[0] != context->input_dimensions[1] ||
        context->weight_dimensions[1] != context->output_dimensions[1] ||
        context->weight_dimensions[2] != 2 || context->weight_dimensions[3] != 2 ||
        context->output_dimensions[2] != context->input_dimensions[2] * 2 ||
        context->output_dimensions[3] != context->input_dimensions[3] * 2 ||
        (context->bias == NULL ? context->bias_count != 0u
                               : context->bias_count !=
                                     (uint32_t)context->output_dimensions[1])) {
        return 1u;
    }
    output_channels = (uint32_t)context->output_dimensions[1];
    maximum_workers = output_channels;
    if (maximum_workers > session->intra_op_thread_count) {
        maximum_workers = session->intra_op_thread_count;
    }
    if (maximum_workers < 2u) {
        return 1u;
    }
    work = multiply_saturated(output_channels, (uint32_t)context->input_dimensions[1]);
    work = multiply_saturated(work, (uint32_t)context->input_dimensions[2]);
    work = multiply_saturated(work, (uint32_t)context->input_dimensions[3]);
    work = multiply_saturated(work, 4u);
    return work >= LW_PARALLEL_CONV_TRANSPOSE_MIN_MULTIPLY_ADDS ? maximum_workers : 1u;
}

static void execute_parallel_conv_transpose_slice(void* opaque, uint32_t worker_index,
                                                  uint32_t worker_count) {
    lw_parallel_conv_transpose_context* context =
        (lw_parallel_conv_transpose_context*)opaque;
    const uint32_t output_channels = (uint32_t)context->output_dimensions[1];
    const uint32_t channel_begin =
        (uint32_t)(((uint64_t)output_channels * worker_index) / worker_count);
    const uint32_t channel_end =
        (uint32_t)(((uint64_t)output_channels * (worker_index + 1u)) / worker_count);
    if (lw_simd_level_is_avx2(context->simd_level)) {
        lw_avx2_conv_transpose2x2_stride2_range_f32(
            context->input, context->weights, context->bias, context->output,
            context->input_dimensions, context->output_dimensions, channel_begin, channel_end);
    } else if (lw_simd_level_is_neon(context->simd_level)) {
        lw_neon_conv_transpose2x2_stride2_range_f32(
            context->input, context->weights, context->bias, context->output,
            context->input_dimensions, context->output_dimensions, channel_begin, channel_end);
    } else if (lw_simd_level_is_sse2(context->simd_level)) {
        lw_sse2_conv_transpose2x2_stride2_range_f32(
            context->input, context->weights, context->bias, context->output,
            context->input_dimensions, context->output_dimensions, channel_begin, channel_end);
    } else {
        lw_scalar_conv_transpose2x2_stride2_range_f32(
            context->input, context->weights, context->bias, context->output,
            context->input_dimensions, context->output_dimensions, channel_begin, channel_end);
    }
}

static lw_status dispatch_parallel_conv_transpose(
    lw_session* session, const float* input, const float* weights, const float* bias,
    uint32_t bias_count, float* output, const int32_t input_dimensions[4],
    const int32_t weight_dimensions[4], const int32_t output_dimensions[4],
    const int32_t kernel[2], const int32_t strides[2], const int32_t dilations[2],
    const int32_t pads[4], uint32_t groups, lw_simd_level simd_level,
    lw_execution_profile* profile) {
    lw_parallel_conv_transpose_context context;
    uint32_t worker_count;
    memset(&context, 0, sizeof(context));
    context.input = input;
    context.weights = weights;
    context.bias = bias;
    context.output = output;
    memcpy(context.input_dimensions, input_dimensions, sizeof(context.input_dimensions));
    memcpy(context.weight_dimensions, weight_dimensions, sizeof(context.weight_dimensions));
    memcpy(context.output_dimensions, output_dimensions, sizeof(context.output_dimensions));
    memcpy(context.kernel, kernel, sizeof(context.kernel));
    memcpy(context.strides, strides, sizeof(context.strides));
    memcpy(context.dilations, dilations, sizeof(context.dilations));
    memcpy(context.pads, pads, sizeof(context.pads));
    context.groups = groups;
    context.bias_count = bias_count;
    context.simd_level = simd_level;
    worker_count = parallel_conv_transpose_worker_count(session, &context);
    if (profile != NULL && worker_count < LW_EXECUTION_PROFILE_THREAD_HISTOGRAM_CAPACITY &&
        profile->conv_transpose_thread_histogram[worker_count] != UINT64_MAX) {
        ++profile->conv_transpose_thread_histogram[worker_count];
    }
    if (worker_count <= 1u) {
        return LW_STATUS_UNSUPPORTED;
    }
    lw_thread_pool_run(session->thread_pool, worker_count,
                       execute_parallel_conv_transpose_slice, &context);
    return LW_STATUS_OK;
}

static const lw_prepared_constant* prepared_constant_for_node(
    const lw_session* session, uint32_t node_index, lw_execution_profile* profile) {
#if !defined(LW_EXPERIMENTAL_PREPARED_EXECUTION)
    (void)profile;
#endif
#if defined(LW_EXPERIMENTAL_PREPARED_EXECUTION)
    if (session->execution_nodes != NULL && node_index < session->execution_node_count) {
        const lw_prepared_constant* prepared =
            session->execution_nodes[node_index].prepared_constant;
        if (profile != NULL && profile->prepared_binding_lookups != UINT64_MAX) {
            ++profile->prepared_binding_lookups;
            if (prepared != NULL) {
                if (profile->prepared_binding_hits != UINT64_MAX) {
                    ++profile->prepared_binding_hits;
                }
            } else if (profile->prepared_binding_fallbacks != UINT64_MAX) {
                ++profile->prepared_binding_fallbacks;
            }
        }
        return prepared;
    }
#endif
    if (session->prepared_constants == NULL) {
        return NULL;
    }
    return &session->prepared_constants[node_index];
}

/* Layout attention uses paired heads, while its projections share a single
 * weight matrix. Split complete rows so every dot product keeps its order. */
typedef struct {
    const float *a, *b;
    float* dst;
    uint32_t rows, inner, columns;
    size_t total_rows, weight_stride;
    lw_status status[LW_PARALLEL_MAX_WORKERS];
} document_matmul;

static void document_matmul_rows(void* opaque, uint32_t worker, uint32_t workers) {
    document_matmul* m = (document_matmul*)opaque;
    size_t first = m->total_rows * worker / workers;
    const size_t end = m->total_rows * (worker + 1u) / workers;
    while (first < end) {
        size_t batch = first / m->rows;
        size_t limit = (batch + 1u) * m->rows;
        if (limit > end) limit = end;
        m->status[worker] = lw_matmul_shared_f32(
            m->a + first * m->inner, m->b + batch * m->weight_stride,
            m->dst + first * m->columns, 1u, (uint32_t)(limit - first), m->inner, m->columns);
        if (m->status[worker] != LW_STATUS_OK) return;
        first = limit;
    }
}

static lw_status try_document_matmul(lw_session* session, const lw_runtime_tensor* left,
                                     const lw_runtime_tensor* right, const float* a,
                                     const float* b, float* dst) {
    document_matmul m = {0};
    uint32_t workers;
    lw_thread_pool* pool = lw_session_execution_pool(session, &workers);
    m.a = a;
    m.b = b;
    m.dst = dst;
    m.rows = (uint32_t)left->dimensions[left->rank - 2u];
    m.inner = (uint32_t)left->dimensions[left->rank - 1u];
    m.columns = (uint32_t)right->dimensions[right->rank - 1u];
    m.total_rows = (size_t)(tensor_element_count(left) / m.inner);
    if (workers == 0u || m.total_rows < workers || m.total_rows > SIZE_MAX / workers ||
        m.total_rows * m.columns < UINT64_C(1000000) / m.inner)
        return LW_STATUS_UNSUPPORTED;
    if (right->rank != 2u) {
        if (right->rank != left->rank) return LW_STATUS_UNSUPPORTED;
        for (uint32_t i = 0; i + 2u < left->rank; ++i)
            if (left->dimensions[i] != right->dimensions[i]) return LW_STATUS_UNSUPPORTED;
        m.weight_stride = (size_t)m.inner * m.columns;
    }
    lw_thread_pool_run(pool, workers, document_matmul_rows, &m);
    for (uint32_t i = 0; i < workers; ++i)
        if (m.status[i] != LW_STATUS_OK) return m.status[i];
    return LW_STATUS_OK;
}

typedef struct {
    const float* src;
    float* dst;
    uint64_t count;
    lw_status status[LW_PARALLEL_MAX_WORKERS];
} sigmoid_task;

static void sigmoid_range(void* opaque, uint32_t worker, uint32_t workers) {
    sigmoid_task* task = (sigmoid_task*)opaque;
    uint64_t start = task->count * worker / workers;
    uint64_t end = task->count * (worker + 1u) / workers;
    task->status[worker] = lw_scalar_sigmoid_f32(task->src + start, task->dst + start, end - start);
}

static lw_status dispatch_node(lw_session* session, const uint8_t* node, uint32_t node_index,
                               uint32_t graph_input_index, const float* graph_input,
                               lw_simd_level simd_level, lw_execution_profile* profile) {
    const lw_model* model = session->model;
    const uint16_t op = lwm_read_u16(node);
    const uint16_t input_count = lwm_read_u16(node + 2);
    const uint16_t output_count = lwm_read_u16(node + 4);
    const uint64_t param_offset = lwm_read_u64(node + 56);
    const uint8_t* params = param_offset == 0u ? NULL : model->bytes + (size_t)param_offset;
    const lw_runtime_tensor* input_tensors[LWM_V0_MAX_NODE_INPUTS];
    int integer_reduction = (op == LW_OP_REDUCE_MAX || op == LW_OP_REDUCE_MIN);
    const float* inputs[LWM_V0_MAX_NODE_INPUTS];
    lw_runtime_tensor* output_tensor;
    float* output;
    uint32_t index;
    const lw_prepared_constant* prepared_constant;
    lw_packed_conv1x1_kernel_fn bound_kernel = NULL;
    lw_packed_conv3x3_kernel_fn bound_conv3x3_kernel = NULL;

    if (op == LW_OP_TILE || op == LW_OP_SQUEEZE || op == LW_OP_UNSQUEEZE || op == LW_OP_RESHAPE ||
        op == LW_OP_TRANSPOSE) {
        const lw_runtime_tensor* source;
        const uint8_t* data;
        uint8_t* result;
        uint32_t source_index;
        if (input_count == 0u || output_count != 1u) return LW_STATUS_INVALID_SHAPE;
        source_index = lwm_read_u32(node + 8u);
        source = &session->tensors[source_index];
        if (op == LW_OP_TILE || source->dtype != LW_DTYPE_F32) {
            index = lwm_read_u32(node + 40u);
            output_tensor = &session->tensors[index];
            data = (const uint8_t*)(const void*)tensor_input_data(session, source_index, graph_input_index, graph_input);
            result = (uint8_t*)(void*)tensor_output_data(session, index);
            if (data == NULL || result == NULL || source->dtype != output_tensor->dtype)
                return LW_STATUS_INVALID_SHAPE;
            if (op == LW_OP_TILE) {
                uint32_t item_size = source->dtype == LW_DTYPE_I64 ? 8u : source->dtype == LW_DTYPE_U8 ? 1u : 4u;
                uint64_t i, count = output_tensor->byte_size / item_size;
                for (i = 0u; i < count; ++i) {
                    uint64_t remaining = i, offset = 0u, stride = 1u;
                    uint32_t axis = source->rank;
                    while (axis != 0u) {
                        uint32_t repeat_dim = (uint32_t)output_tensor->dimensions[--axis];
                        uint32_t input_dim = (uint32_t)source->dimensions[axis];
                        offset += (remaining % repeat_dim % input_dim) * stride;
                        remaining /= repeat_dim;
                        stride *= input_dim;
                    }
                    memcpy(result + i * item_size, data + offset * item_size, item_size);
                }
            } else if (op == LW_OP_TRANSPOSE) {
                uint32_t item_size = source->dtype == LW_DTYPE_I64 ? 8u : source->dtype == LW_DTYPE_U8 ? 1u : 4u;
                uint64_t strides[LW_MAX_DIMS], stride = 1u, i;
                uint32_t axis = source->rank;
                uint32_t axes = lwm_read_u16(params + 2u);
                while (axis != 0u) {
                    --axis;
                    strides[axis] = stride;
                    stride *= (uint32_t)source->dimensions[axis];
                }
                for (i = 0u; i < stride; ++i) {
                    uint64_t remaining = i, offset = 0u;
                    axis = source->rank;
                    while (axis != 0u) {
                        uint32_t dim = (uint32_t)output_tensor->dimensions[--axis];
                        uint32_t from = axes == 0u ? source->rank - 1u - axis :
                                        lwm_read_u32(params + 4u + axis * 4u);
                        offset += (remaining % dim) * strides[from];
                        remaining /= dim;
                    }
                    memcpy(result + i * item_size, data + offset * item_size, item_size);
                }
            } else {
                if (input_count != 1u || source->byte_size != output_tensor->byte_size)
                    return LW_STATUS_INVALID_SHAPE;
                memmove(result, data, (size_t)source->byte_size);
            }
            return LW_STATUS_OK;
        }
    }
    if (op == LW_OP_CONCAT) {
        index = lwm_read_u32(node + 40u);
        output_tensor = &session->tensors[index];
        if (output_tensor->dtype != LW_DTYPE_F32) {
            uint32_t k, rank = output_tensor->rank;
            int32_t axis = lwm_read_i32(params + 4u);
            uint64_t outer = 1u, group, written = 0u;
            uint8_t* destination = (uint8_t*)(void*)tensor_output_data(session, index);
            if (axis < 0) axis += (int32_t)rank;
            if (destination == NULL || axis < 0 || (uint32_t)axis >= rank)
                return LW_STATUS_INVALID_SHAPE;
            for (k = 0u; k < (uint32_t)axis; ++k)
                outer *= (uint32_t)output_tensor->dimensions[k];
            for (k = 0u; k < input_count; ++k) {
                uint32_t source_index = lwm_read_u32(node + 8u + k * 4u);
                input_tensors[k] = &session->tensors[source_index];
                inputs[k] = tensor_input_data(session, source_index, graph_input_index, graph_input);
                if (inputs[k] == NULL) return LW_STATUS_INVALID_SHAPE;
            }
            for (group = 0u; group < outer; ++group) {
                for (k = 0u; k < input_count; ++k) {
                    uint64_t size = input_tensors[k]->byte_size / outer;
                    const uint8_t* source = (const uint8_t*)(const void*)inputs[k];
                    memcpy(destination + written, source + group * size, (size_t)size);
                    written += size;
                }
            }
            return LW_STATUS_OK;
        }
    }
    if (op == LW_OP_SCATTER_ND) {
        const lw_runtime_tensor* source;
        const lw_runtime_tensor* layout;
        const uint8_t* data;
        const uint8_t* updates;
        const int64_t* indices;
        uint8_t* result;
        uint32_t source_index, index_index, update_index, tuple, axis;
        uint64_t row, rows, slice_bytes;
        if (input_count != 3u || output_count != 1u) return LW_STATUS_INVALID_SHAPE;
        source_index = lwm_read_u32(node + 8u);
        index_index = lwm_read_u32(node + 12u);
        update_index = lwm_read_u32(node + 16u);
        source = &session->tensors[source_index];
        layout = &session->tensors[index_index];
        data = (const uint8_t*)(const void*)tensor_input_data(session, source_index, graph_input_index, graph_input);
        indices = (const int64_t*)(const void*)tensor_input_data(session, index_index, graph_input_index, graph_input);
        updates = (const uint8_t*)(const void*)tensor_input_data(session, update_index, graph_input_index, graph_input);
        result = (uint8_t*)(void*)tensor_output_data(session, lwm_read_u32(node + 40u));
        if (data == NULL || indices == NULL || updates == NULL || result == NULL)
            return LW_STATUS_INVALID_SHAPE;
        tuple = (uint32_t)layout->dimensions[layout->rank - 1u];
        rows = layout->byte_size / (sizeof(*indices) * tuple);
        slice_bytes = session->tensors[update_index].byte_size / rows;
        memcpy(result, data, (size_t)source->byte_size);
        for (row = 0u; row < rows; ++row) {
            uint64_t offset = 0u;
            for (axis = 0u; axis < tuple; ++axis) {
                int64_t dim = source->dimensions[axis];
                int64_t coordinate = indices[row * tuple + axis];
                if (coordinate < 0) coordinate += dim;
                if (coordinate < 0 || coordinate >= dim) return LW_STATUS_OUT_OF_BOUNDS;
                offset = offset * (uint64_t)dim + (uint64_t)coordinate;
            }
            memcpy(result + offset * slice_bytes, updates + row * slice_bytes, (size_t)slice_bytes);
        }
        return LW_STATUS_OK;
    }
    if (op == LW_OP_GATHER_ND) {
        const lw_runtime_tensor* data_tensor;
        const lw_runtime_tensor* index_tensor;
        const uint8_t* data;
        const int64_t* indices;
        uint32_t data_index, index_index, batch, tuple, axis, item_size;
        uint64_t row, row_count, rows_per_batch = 1u, items_per_batch = 1u, slice_items = 1u;
        if (input_count != 2u || output_count != 1u) return LW_STATUS_INVALID_SHAPE;
        data_index = lwm_read_u32(node + 8u);
        index_index = lwm_read_u32(node + 12u);
        data_tensor = &session->tensors[data_index];
        index_tensor = &session->tensors[index_index];
        data = (const uint8_t*)(const void*)tensor_input_data(session, data_index, graph_input_index, graph_input);
        indices = (const int64_t*)(const void*)tensor_input_data(session, index_index, graph_input_index, graph_input);
        output = tensor_output_data(session, lwm_read_u32(node + 40u));
        if (data == NULL || indices == NULL || output == NULL) return LW_STATUS_INVALID_SHAPE;
        batch = lwm_read_u32(params + 4u);
        tuple = (uint32_t)index_tensor->dimensions[index_tensor->rank - 1u];
        for (axis = batch; axis + 1u < index_tensor->rank; ++axis)
            rows_per_batch *= (uint32_t)index_tensor->dimensions[axis];
        for (axis = batch; axis < data_tensor->rank; ++axis) {
            items_per_batch *= (uint32_t)data_tensor->dimensions[axis];
            if (axis >= batch + tuple) slice_items *= (uint32_t)data_tensor->dimensions[axis];
        }
        item_size = data_tensor->dtype == LW_DTYPE_I64 ? 8u : data_tensor->dtype == LW_DTYPE_U8 ? 1u : 4u;
        row_count = index_tensor->byte_size / (sizeof(*indices) * tuple);
        for (row = 0u; row < row_count; ++row) {
            uint64_t offset = 0u;
            for (axis = 0u; axis < tuple; ++axis) {
                int64_t dim = data_tensor->dimensions[batch + axis];
                int64_t coordinate = indices[row * tuple + axis];
                if (coordinate < 0) coordinate += dim;
                if (coordinate < 0 || coordinate >= dim) return LW_STATUS_OUT_OF_BOUNDS;
                offset = offset * (uint64_t)dim + (uint64_t)coordinate;
            }
            offset = (row / rows_per_batch) * items_per_batch + offset * slice_items;
            memcpy((uint8_t*)(void*)output + row * slice_items * item_size,
                   data + offset * item_size, (size_t)(slice_items * item_size));
        }
        return LW_STATUS_OK;
    }
    if (op == LW_OP_SHAPE_TO_FLOAT) {
        const lw_runtime_tensor* reference = input_count == 0u ? NULL :
            &session->tensors[lwm_read_u32(node + 8u)];
        uint32_t i, count = lwm_read_u32(params + 4u);
        output = tensor_output_data(session, lwm_read_u32(node + 40u));
        if (output == NULL) return LW_STATUS_INVALID_SHAPE;
        for (i = 0u; i < count; ++i) {
            uint32_t axis = params[104u+i];
            if (axis == 0u) {
                uint64_t bits = lwm_read_u64(params + 40u + i * 8u);
                int64_t value;
                memcpy(&value, &bits, sizeof(value));
                output[i] = (float)value;
            } else output[i] = (float)reference->dimensions[axis - 1u];
        }
        return LW_STATUS_OK;
    }
    if (op == LW_OP_RANGE) {
        uint32_t i, count;
        int64_t value = lwm_read_i32(params + 4u);
        int64_t step = lwm_read_i32(params + 8u);
        index = lwm_read_u32(node + 40u);
        output_tensor = &session->tensors[index];
        output = tensor_output_data(session, index);
        if (output == NULL) return LW_STATUS_INVALID_SHAPE;
        count = (uint32_t)output_tensor->dimensions[0];
        for (i = 0u; i < count; ++i, value += step) ((int64_t*)(void*)output)[i] = value;
        return LW_STATUS_OK;
    }
    if (op == LW_OP_TOPK || op == LW_OP_ARGMAX) {
        uint32_t axis_index;
        uint64_t outer = 1u, inner = 1u;
        int64_t axis;
        float* values;
        int64_t* indices;
        if (input_count != 1u || output_count != (op == LW_OP_TOPK ? 2u : 1u)) return LW_STATUS_INVALID_SHAPE;
        index = lwm_read_u32(node + 8u);
        input_tensors[0] = &session->tensors[index];
        inputs[0] = tensor_input_data(session, index, graph_input_index, graph_input);
        axis = lwm_read_i32(params + 4u);
        if (axis < 0) axis += input_tensors[0]->rank;
        if (axis < 0 || axis >= input_tensors[0]->rank) return LW_STATUS_INVALID_SHAPE;
        for (axis_index = 0u; axis_index < input_tensors[0]->rank; ++axis_index) {
            if (axis_index < (uint32_t)axis) outer *= (uint32_t)input_tensors[0]->dimensions[axis_index];
            if (axis_index > (uint32_t)axis) inner *= (uint32_t)input_tensors[0]->dimensions[axis_index];
        }
        if (op == LW_OP_ARGMAX) {
            uint32_t extent = (uint32_t)input_tensors[0]->dimensions[axis];
            uint32_t last = lwm_read_u32(params + 12u);
            uint64_t row, column;
            indices = (int64_t*)(void*)tensor_output_data(session, lwm_read_u32(node + 40u));
            if (inputs[0] == NULL || indices == NULL) return LW_STATUS_INVALID_SHAPE;
            for (row = 0u; row < outer; ++row) {
                for (column = 0u; column < inner; ++column) {
                    const float* lane = inputs[0] + row * extent * inner + column;
                    uint32_t best = 0u, current;
                    for (current = 1u; current < extent; ++current) {
                        float value = lane[current * inner], maximum = lane[best * inner];
                        if (value > maximum || (last != 0u && value == maximum)) best = current;
                    }
                    indices[row * inner + column] = (int64_t)best;
                }
            }
            return LW_STATUS_OK;
        }
        values = tensor_output_data(session, lwm_read_u32(node + 40u));
        indices = (int64_t*)(void*)tensor_output_data(session, lwm_read_u32(node + 44u));
        return lw_scalar_topk_f32(inputs[0], values, indices, outer,
            (uint32_t)input_tensors[0]->dimensions[axis], inner,
            lwm_read_u32(params + 8u), lwm_read_u32(params + 12u));
    }
    if (output_count != 1u) {
        return LW_STATUS_UNSUPPORTED;
    }
    for (index = 0u; index < input_count; ++index) {
        uint32_t tensor_index = lwm_read_u32(node + 8u + index * 4u);
        input_tensors[index] = &session->tensors[tensor_index];
        inputs[index] = tensor_input_data(session, tensor_index, graph_input_index, graph_input);
        if (inputs[index] == NULL ||
            (op != LW_OP_CAST && op != LW_OP_INT64_MOD && op != LW_OP_EXPAND && !(op == LW_OP_WHERE && index == 0u) &&
             input_tensors[index]->dtype != LW_DTYPE_F32 &&
             !(integer_reduction && input_tensors[index]->dtype == LW_DTYPE_I32))) {
            return LW_STATUS_UNSUPPORTED;
        }
    }
    index = lwm_read_u32(node + 40);
    output_tensor = &session->tensors[index];
    output = tensor_output_data(session, index);
    if (output == NULL || (op != LW_OP_CAST && op != LW_OP_GREATER && op != LW_OP_LESS && op != LW_OP_INT64_MOD && op != LW_OP_EXPAND &&
                           output_tensor->dtype != LW_DTYPE_F32 &&
                           !(integer_reduction && output_tensor->dtype == LW_DTYPE_I32))) {
        return LW_STATUS_UNSUPPORTED;
    }
    prepared_constant = prepared_constant_for_node(session, node_index, profile);
#if defined(LW_EXPERIMENTAL_PREPARED_EXECUTION)
    if (session->execution_nodes != NULL && node_index < session->execution_node_count &&
        session->execution_nodes[node_index].execution_kind == LW_BOUND_EXEC_CONV1X1_PACKED) {
        bound_kernel = session->execution_nodes[node_index].data.conv1x1.kernel;
    } else if (session->execution_nodes != NULL &&
               node_index < session->execution_node_count &&
               session->execution_nodes[node_index].execution_kind == LW_BOUND_EXEC_CONV3X3_PACKED) {
        bound_conv3x3_kernel = session->execution_nodes[node_index].data.conv3x3.kernel;
    }
#endif

    /* Parameters were structurally validated at model-load time. Each kernel
     * still validates runtime-dependent shapes before reading tensor data. */
    switch (op) {
    case LW_OP_CONV: {
        int32_t kernel[2] = {lwm_read_i32(params + 8), lwm_read_i32(params + 12)};
        int32_t strides[2] = {lwm_read_i32(params + 16), lwm_read_i32(params + 20)};
        int32_t dilations[2] = {lwm_read_i32(params + 24), lwm_read_i32(params + 28)};
        int32_t pads[4] = {lwm_read_i32(params + 32), lwm_read_i32(params + 36),
                           lwm_read_i32(params + 40), lwm_read_i32(params + 44)};
        uint32_t groups = lwm_read_u32(params + 4);
        lw_status parallel_status;
        if (input_count != 2u && input_count != 3u) {
            return LW_STATUS_INVALID_SHAPE;
        }
#if defined(_M_X64) || defined(__x86_64__)
        /* V5 line heads use 1x3 filters over a single feature row. */
        const int line_head = kernel[0] == 1 && kernel[1] == 3 && strides[0] == 1 &&
            input_tensors[0]->dimensions[0] == 1 && input_tensors[0]->dimensions[2] == 1 &&
            output_tensor->dimensions[1] % 4 == 0 && output_tensor->dimensions[3] >= 16;
        const int document = session->document_kernels && kernel[1] == kernel[0] &&
            lw_document_conv_geometry(input_tensors[0]->dimensions, output_tensor->dimensions,
                                      kernel[0], strides[0]);
        if ((line_head || document) && lw_simd_level_is_avx2(simd_level) && groups == 1u &&
            strides[0] == strides[1] && (strides[0] == 1 || strides[0] == 2) &&
            dilations[0] == dilations[1] && dilations[0] <= 16 &&
            pads[0] == (kernel[0] / 2) * dilations[0] && pads[1] == (kernel[1] / 2) * dilations[1] &&
            pads[0] == pads[2] && pads[1] == pads[3]) {
            lw_avx2_document_conv_f32(inputs[0], inputs[1], input_count == 3u ? inputs[2] : NULL,
                output, input_tensors[0]->dimensions, output_tensor->dimensions,
                (uint32_t)kernel[0], (uint32_t)kernel[1], (uint32_t)strides[0],
                (uint32_t)dilations[0], session->thread_pool);
            return LW_STATUS_OK;
        }
#endif
        if (prepared_constant != NULL &&
            prepared_constant->kind == LW_PREPARED_CONSTANT_NEON_SPATIAL_PACKED4) {
            const float* packed_weights =
                (const float*)(const void*)(session->packed_weights +
                                            (size_t)prepared_constant->packed_weight_offset);
            const float* bias = input_count == 3u ? inputs[2] : NULL;
            if (profile != NULL && kernel[0] == 3 &&
                profile->packed_conv3x3_stride2_invocations != UINT64_MAX) {
                ++profile->packed_conv3x3_stride2_invocations;
            }
            parallel_status = dispatch_parallel_conv(
                session, inputs[0], packed_weights, bias, output, input_tensors[0]->dimensions,
                input_tensors[1]->dimensions, output_tensor->dimensions, kernel, strides,
                dilations, pads, groups, LW_PREPARED_CONSTANT_NEON_SPATIAL_PACKED4,
                NULL, NULL, profile);
            if (parallel_status != LW_STATUS_OK) {
                lw_neon_spatial_conv_rows_f32(
                    inputs[0], packed_weights, bias, output, input_tensors[0]->dimensions,
                    output_tensor->dimensions, (uint32_t)kernel[0], (uint32_t)strides[0],
                    0u, (uint32_t)output_tensor->dimensions[2]);
            }
            return LW_STATUS_OK;
        }
        {
            if (prepared_constant != NULL &&
                prepared_constant->kind == LW_PREPARED_CONSTANT_CONV1X1_PACKED4) {
                const float* packed_weights =
                    (const float*)(const void*)(session->packed_weights +
                                                (size_t)prepared_constant->packed_weight_offset);
                if (profile != NULL && profile->packed_conv1x1_invocations != UINT64_MAX) {
                    ++profile->packed_conv1x1_invocations;
                }
                parallel_status = dispatch_parallel_conv(
                    session, inputs[0], packed_weights,
                    input_count == 3u ? inputs[2] : NULL, output,
                    input_tensors[0]->dimensions, input_tensors[1]->dimensions,
                    output_tensor->dimensions, kernel, strides, dilations, pads, groups, 1u,
                    bound_kernel, NULL, profile);
                if (parallel_status == LW_STATUS_OK) {
                    return LW_STATUS_OK;
                }
                if (bound_kernel != NULL) {
                    bound_kernel(inputs[0], packed_weights,
                                 input_count == 3u ? inputs[2] : NULL, output,
                                 input_tensors[0]->dimensions, output_tensor->dimensions);
                } else {
                    lw_packed_conv1x1_f32(
                        inputs[0], packed_weights, input_count == 3u ? inputs[2] : NULL,
                        output, input_tensors[0]->dimensions, output_tensor->dimensions);
                }
                return LW_STATUS_OK;
            }
        }
        {
            if (prepared_constant != NULL &&
                prepared_constant->kind == LW_PREPARED_CONSTANT_CONV3X3_STRIDE2_PACKED8) {
                const float* packed_weights =
                    (const float*)(const void*)(session->packed_weights +
                                                (size_t)prepared_constant->packed_weight_offset);
                if (profile != NULL &&
                    profile->packed_conv3x3_stride2_invocations != UINT64_MAX) {
                    ++profile->packed_conv3x3_stride2_invocations;
                }
                parallel_status = dispatch_parallel_conv(
                    session, inputs[0], packed_weights,
                    input_count == 3u ? inputs[2] : NULL, output,
                    input_tensors[0]->dimensions, input_tensors[1]->dimensions,
                    output_tensor->dimensions, kernel, strides, dilations, pads, groups,
                    LW_PREPARED_CONSTANT_CONV3X3_STRIDE2_PACKED8, NULL, bound_conv3x3_kernel, profile);
                if (parallel_status == LW_STATUS_OK) {
                    return LW_STATUS_OK;
                }
                if (bound_conv3x3_kernel != NULL) {
                    bound_conv3x3_kernel(inputs[0], packed_weights,
                                         input_count == 3u ? inputs[2] : NULL, output,
                                         input_tensors[0]->dimensions, output_tensor->dimensions);
                } else {
                    lw_packed_conv3x3_stride2_pad1_f32(
                        inputs[0], packed_weights, input_count == 3u ? inputs[2] : NULL,
                        output, input_tensors[0]->dimensions, output_tensor->dimensions);
                }
                return LW_STATUS_OK;
            }
        }
        if (profile != NULL && profile->unpacked_conv_invocations != UINT64_MAX) {
            ++profile->unpacked_conv_invocations;
        }
        parallel_status = dispatch_parallel_conv(
            session, inputs[0], inputs[1], input_count == 3u ? inputs[2] : NULL, output,
            input_tensors[0]->dimensions, input_tensors[1]->dimensions, output_tensor->dimensions,
            kernel, strides, dilations, pads, groups, 0u, NULL, NULL, profile);
        if (parallel_status == LW_STATUS_OK) {
            return LW_STATUS_OK;
        }
        return lw_scalar_conv2d_f32(
            inputs[0], inputs[1], input_count == 3u ? inputs[2] : NULL,
            input_count == 3u ? (uint32_t)tensor_element_count(input_tensors[2]) : 0u, output,
            input_tensors[0]->dimensions, input_tensors[1]->dimensions, output_tensor->dimensions,
            kernel, strides, dilations, pads, groups);
    }
    case LW_OP_ADD:
    case LW_OP_MUL:
    case LW_OP_DIV:
    case LW_OP_SUB:
    case LW_OP_POW:
    case LW_OP_PRELU: {
        lw_scalar_binary_op operation =
            op == LW_OP_PRELU ? LW_SCALAR_BINARY_PRELU :
            op == LW_OP_ADD ? LW_SCALAR_BINARY_ADD
                            : (op == LW_OP_MUL ? LW_SCALAR_BINARY_MUL
                                                : (op == LW_OP_DIV ? LW_SCALAR_BINARY_DIV
                                                                    : (op == LW_OP_SUB
                                                                           ? LW_SCALAR_BINARY_SUB
                                                                           : LW_SCALAR_BINARY_POW)));
        if (input_count != 2u) {
            return LW_STATUS_INVALID_SHAPE;
        }
        return lw_scalar_binary_f32(operation, inputs[0], input_tensors[0]->rank,
                                    input_tensors[0]->dimensions, inputs[1], input_tensors[1]->rank,
                                    input_tensors[1]->dimensions, output, output_tensor->rank,
                                    output_tensor->dimensions);
    }
    case LW_OP_ERF: {
        uint64_t element_count;
        if (input_count != 1u) {
            return LW_STATUS_INVALID_SHAPE;
        }
        element_count = tensor_element_count(input_tensors[0]);
        if (lw_simd_level_is_avx2(simd_level)) {
            lw_avx2_erf_f32(inputs[0], output, element_count);
            return LW_STATUS_OK;
        }
#if defined(__EMSCRIPTEN__)
        if (lw_simd_level_is_sse2(simd_level)) {
            lw_wasm128_erf_f32(inputs[0], output, element_count);
            return LW_STATUS_OK;
        }
#endif
        return lw_scalar_erf_f32(inputs[0], output, element_count);
    }
    case LW_OP_HARD_SIGMOID: {
        float alpha;
        float beta;
        uint64_t element_count;
        if (input_count != 1u) {
            return LW_STATUS_INVALID_SHAPE;
        }
        alpha = read_f32(params + 4);
        beta = read_f32(params + 8);
        element_count = tensor_element_count(input_tensors[0]);
        if (lw_simd_level_is_avx2(simd_level)) {
            lw_avx2_hard_sigmoid_exact_f32(inputs[0], output, element_count, alpha, beta);
            return LW_STATUS_OK;
        }
        return lw_scalar_hard_sigmoid_f32(inputs[0], output, element_count, alpha, beta);
    }
    case LW_OP_BATCH_NORMALIZATION:
        return input_count == 5u
                   ? lw_scalar_batch_normalization_f32(
                         inputs[0], inputs[1], inputs[2], inputs[3], inputs[4],
                         (uint32_t)tensor_element_count(input_tensors[1]), read_f32(params + 4),
                         output, input_tensors[0]->rank, input_tensors[0]->dimensions)
                   : LW_STATUS_INVALID_SHAPE;
    case LW_OP_REDUCE_MAX:
    case LW_OP_REDUCE_MIN:
    case LW_OP_REDUCE_SUM: {
        uint32_t rank = input_tensors[0]->rank;
        uint32_t axes_count = lwm_read_u16(params + 2u);
        uint64_t strides[LW_MAX_DIMS] = {0};
        uint64_t stride = 1u, i;
        int reduced[LW_MAX_DIMS] = {0};
        int is_integer = output_tensor->dtype == LW_DTYPE_I32;
        int32_t* integer_output = (int32_t*)(void*)output;
        const int32_t* integer_input = (const int32_t*)(const void*)inputs[0];
        for (index = 0u; index < axes_count; ++index) {
            int32_t axis = lwm_read_i32(params + 12u + index * 4u);
            if (axis < 0) axis += (int32_t)rank;
            reduced[axis] = 1;
        }
        for (index = rank; index != 0u;) {
            --index;
            if (axes_count == 0u && lwm_read_u32(params + 8u) == 0u) reduced[index] = 1;
            if (!reduced[index]) {
                strides[index] = stride;
                stride *= (uint32_t)input_tensors[0]->dimensions[index];
            }
        }
        /* DocLayout mask bounds reduce contiguous rows or complete planes. */
        {
            uint64_t span = 1u;
            for (index = rank; index != 0u && reduced[index - 1u]; --index)
                span *= (uint32_t)input_tensors[0]->dimensions[index - 1u];
            if (span * stride == tensor_element_count(input_tensors[0])) {
                for (i = 0u; i < stride; ++i) {
                    if (is_integer) {
                        const int32_t* row = integer_input + i * span;
                        int32_t best = row[0];
                        for (uint64_t j = 1; j < span; ++j)
                            if (op == LW_OP_REDUCE_MAX ? row[j] > best : row[j] < best)
                                best = row[j];
                        integer_output[i] = best;
                    } else {
                        const float* row = inputs[0] + i * span;
                        float value = 0.0f;
                        if (op == LW_OP_REDUCE_SUM) {
                            for (uint64_t j = 0; j < span; ++j) value += row[j];
                        } else {
                            value = op == LW_OP_REDUCE_MAX ? -INFINITY : INFINITY;
                            for (uint64_t j = 0; j < span; ++j)
                                if (isnan(row[j]) || (op == LW_OP_REDUCE_MAX ?
                                                       row[j] > value : row[j] < value))
                                    value = row[j];
                        }
                        output[i] = value;
                    }
                }
                return LW_STATUS_OK;
            }
        }
        for (i = 0u; i < stride; ++i) {
            if (is_integer) integer_output[i] = op == LW_OP_REDUCE_MAX ? INT32_MIN : INT32_MAX;
            else output[i] = op == LW_OP_REDUCE_MAX ? -INFINITY : op == LW_OP_REDUCE_MIN ? INFINITY : 0.0f;
        }
        for (i = 0u; i < tensor_element_count(input_tensors[0]); ++i) {
            uint64_t offset = 0u, remaining = i;
            for (index = rank; index != 0u;) {
                uint32_t dim = (uint32_t)input_tensors[0]->dimensions[--index];
                offset += (remaining % dim) * strides[index];
                remaining /= dim;
            }
            if (is_integer) {
                int32_t value = integer_input[i];
                if (op == LW_OP_REDUCE_MAX ? value > integer_output[offset] : value < integer_output[offset])
                    integer_output[offset] = value;
            } else {
                float value = inputs[0][i];
                if (op == LW_OP_REDUCE_SUM) output[offset] += value;
                else if (isnan(value) ||
                         (op == LW_OP_REDUCE_MAX ? value > output[offset] : value < output[offset]))
                    output[offset] = value;
            }
        }
        return LW_STATUS_OK;
    }
    case LW_OP_REDUCE_MEAN: {
        int32_t axes[LW_MAX_DIMS];
        uint32_t axes_count = lwm_read_u16(params + 2);
        if (input_count != 1u) {
            return LW_STATUS_INVALID_SHAPE;
        }
        for (index = 0u; index < axes_count; ++index) {
            axes[index] = lwm_read_i32(params + 12u + index * 4u);
        }
        return lw_scalar_reduce_mean_f32(inputs[0], output, input_tensors[0]->rank,
                                         input_tensors[0]->dimensions, axes_count, axes,
                                         lwm_read_u32(params + 4), lwm_read_u32(params + 8),
                                         output_tensor->rank, output_tensor->dimensions);
    }
    case LW_OP_RELU: {
        uint64_t element_count;
        if (input_count != 1u) {
            return LW_STATUS_INVALID_SHAPE;
        }
        element_count = tensor_element_count(input_tensors[0]);
        if (lw_simd_level_is_avx2(simd_level)) {
            lw_avx2_relu_f32(inputs[0], output, element_count);
            return LW_STATUS_OK;
        }
        return lw_scalar_relu_f32(inputs[0], output, element_count);
    }
    case LW_OP_AVERAGE_POOL: {
        int32_t kernel[2] = {lwm_read_i32(params + 8), lwm_read_i32(params + 12)};
        int32_t strides[2] = {lwm_read_i32(params + 16), lwm_read_i32(params + 20)};
        int32_t pads[4] = {lwm_read_i32(params + 24), lwm_read_i32(params + 28),
                           lwm_read_i32(params + 32), lwm_read_i32(params + 36)};
        if (input_count != 1u) {
            return LW_STATUS_INVALID_SHAPE;
        }
        return lw_scalar_average_pool2d_f32(inputs[0], output, input_tensors[0]->dimensions,
                                            output_tensor->dimensions, kernel, strides, pads,
                                            lwm_read_u32(params + 40), lwm_read_u32(params + 44));
    }
    case LW_OP_SQUEEZE:
    case LW_OP_TRANSPOSE:
    case LW_OP_UNSQUEEZE: {
        int32_t axes[LW_MAX_DIMS];
        uint32_t axes_count = lwm_read_u16(params + 2);
        if (input_count != 1u) {
            return LW_STATUS_INVALID_SHAPE;
        }
        for (index = 0u; index < axes_count; ++index) {
            axes[index] = lwm_read_i32(params + 4u + index * 4u);
        }
        if (op == LW_OP_SQUEEZE) {
            return lw_scalar_squeeze_f32(inputs[0], output, input_tensors[0]->rank,
                                         input_tensors[0]->dimensions, axes_count, axes,
                                         output_tensor->rank, output_tensor->dimensions);
        }
        if (op == LW_OP_UNSQUEEZE) {
            return lw_scalar_unsqueeze_f32(inputs[0], output, input_tensors[0]->rank,
                                           input_tensors[0]->dimensions, axes_count, axes,
                                           output_tensor->rank, output_tensor->dimensions);
        }
        return lw_scalar_transpose_f32(inputs[0], output, input_tensors[0]->rank,
                                       input_tensors[0]->dimensions, axes_count, axes,
                                       output_tensor->dimensions);
    }
    case LW_OP_BATCH_ROW_DOT: {
        uint32_t batch, i, j, k;
        uint32_t batches = (uint32_t)output_tensor->dimensions[0];
        uint32_t m = (uint32_t)output_tensor->dimensions[1];
        uint32_t n = (uint32_t)output_tensor->dimensions[2];
        uint32_t d = (uint32_t)input_tensors[0]->dimensions[2];
        for (batch = 0u; batch < batches; ++batch) {
            const float* left = inputs[0] + (input_tensors[0]->dimensions[0] == 1 ? 0u : (uint64_t)batch * m * d);
            const float* right = inputs[1] + (input_tensors[1]->dimensions[0] == 1 ? 0u : (uint64_t)batch * n * d);
            for (i = 0u; i < m; ++i) {
                const float* a = left + (uint64_t)i * d;
                for (j = 0u; j < n; ++j) {
                    const float* b = right + (uint64_t)j * d;
                    float sum = 0.0f;
                    for (k = 0u; k < d; ++k) sum += a[k] * b[k];
                    output[((uint64_t)batch * m + i) * n + j] = sum;
                }
            }
        }
        return LW_STATUS_OK;
    }
    case LW_OP_MATMUL: {
        uint64_t batch_count = 1u;
        uint32_t rank = input_tensors[0]->rank;
        if (input_count != 2u || rank < 2u || input_tensors[1]->rank < 2u) {
            return LW_STATUS_UNSUPPORTED;
        }
        if (session->document_kernels ||
            (session->external_thread_pool != NULL && input_tensors[1]->rank > 2u &&
             lw_simd_level_is_avx2(simd_level))) {
            lw_status status = try_document_matmul(session, input_tensors[0], input_tensors[1],
                                                    inputs[0], inputs[1], output);
            if (status != LW_STATUS_UNSUPPORTED) return status;
        }
        if (input_tensors[1]->rank != 2u) {
            if (profile != NULL && profile->unpacked_matmul_invocations != UINT64_MAX) {
                ++profile->unpacked_matmul_invocations;
            }
            return lw_scalar_matmul_f32(inputs[0], inputs[1], output, rank,
                                        input_tensors[0]->dimensions, input_tensors[1]->rank,
                                        input_tensors[1]->dimensions, output_tensor->rank,
                                        output_tensor->dimensions);
        }
        for (index = 0u; index + 2u < rank; ++index) {
            batch_count *= (uint32_t)input_tensors[0]->dimensions[index];
        }
        if (batch_count > UINT32_MAX) {
            return LW_STATUS_OUT_OF_BOUNDS;
        }
        {
            if ((lw_simd_level_is_avx2(simd_level) || lw_simd_level_is_neon(simd_level)) &&
                prepared_constant != NULL &&
                prepared_constant->kind == LW_PREPARED_CONSTANT_MATMUL_PACKED16) {
                const float* packed_weights =
                    (const float*)(const void*)(session->packed_weights +
                                                (size_t)prepared_constant->packed_weight_offset);
                const uint32_t rows = (uint32_t)input_tensors[0]->dimensions[rank - 2u];
                const uint32_t inner = (uint32_t)input_tensors[0]->dimensions[rank - 1u];
                const uint32_t columns = (uint32_t)input_tensors[1]->dimensions[1];
                if (profile != NULL && profile->packed_matmul_invocations != UINT64_MAX) {
                    ++profile->packed_matmul_invocations;
                }
                if (lw_simd_level_is_neon(simd_level)) {
                    lw_neon_packed_matmul_shared_f32(inputs[0], packed_weights, NULL, output,
                                                     (uint32_t)batch_count, rows, inner, columns);
                } else {
                    lw_avx2_packed_matmul_shared_f32(inputs[0], packed_weights, output,
                                                     (uint32_t)batch_count, rows, inner, columns);
                }
                return LW_STATUS_OK;
            }
        }
        if (profile != NULL && profile->unpacked_matmul_invocations != UINT64_MAX) {
            ++profile->unpacked_matmul_invocations;
        }
        return lw_matmul_shared_f32(inputs[0], inputs[1], output, (uint32_t)batch_count,
                                    (uint32_t)input_tensors[0]->dimensions[rank - 2u],
                                    (uint32_t)input_tensors[0]->dimensions[rank - 1u],
                                    (uint32_t)input_tensors[1]->dimensions[1]);
    }
    case LW_OP_SOFTMAX:
        return input_count == 1u
                   ? lw_scalar_softmax_f32(inputs[0], output, input_tensors[0]->rank,
                                           input_tensors[0]->dimensions, lwm_read_i32(params + 4))
                   : LW_STATUS_INVALID_SHAPE;
    case LW_OP_RESHAPE:
        return input_count == 1u
                   ? lw_scalar_reshape_f32(inputs[0], output, input_tensors[0]->rank,
                                           input_tensors[0]->dimensions, output_tensor->rank,
                                           output_tensor->dimensions)
                   : LW_STATUS_INVALID_SHAPE;
    case LW_OP_CONCAT: {
        uint32_t ranks[LWM_V0_MAX_NODE_INPUTS];
        const int32_t* dimensions[LWM_V0_MAX_NODE_INPUTS];
        for (index = 0u; index < input_count; ++index) {
            ranks[index] = input_tensors[index]->rank;
            dimensions[index] = input_tensors[index]->dimensions;
        }
        return lw_scalar_concat_f32(inputs, input_count, ranks, dimensions, output,
                                    output_tensor->rank, output_tensor->dimensions,
                                    lwm_read_i32(params + 4));
    }
    case LW_OP_CONV_TRANSPOSE: {
        int32_t kernel[2] = {lwm_read_i32(params + 8), lwm_read_i32(params + 12)};
        int32_t strides[2] = {lwm_read_i32(params + 16), lwm_read_i32(params + 20)};
        int32_t dilations[2] = {lwm_read_i32(params + 24), lwm_read_i32(params + 28)};
        int32_t pads[4] = {lwm_read_i32(params + 32), lwm_read_i32(params + 36),
                           lwm_read_i32(params + 40), lwm_read_i32(params + 44)};
        if (input_count != 2u && input_count != 3u) {
            return LW_STATUS_INVALID_SHAPE;
        }
        if (dispatch_parallel_conv_transpose(
                session, inputs[0], inputs[1], input_count == 3u ? inputs[2] : NULL,
                input_count == 3u ? (uint32_t)tensor_element_count(input_tensors[2]) : 0u,
                output, input_tensors[0]->dimensions, input_tensors[1]->dimensions,
                output_tensor->dimensions, kernel, strides, dilations, pads,
                lwm_read_u32(params + 4), simd_level, profile) == LW_STATUS_OK) {
            return LW_STATUS_OK;
        }
        return lw_scalar_conv_transpose2d_f32(
            inputs[0], inputs[1], input_count == 3u ? inputs[2] : NULL,
            input_count == 3u ? (uint32_t)tensor_element_count(input_tensors[2]) : 0u, output,
            input_tensors[0]->dimensions, input_tensors[1]->dimensions, output_tensor->dimensions,
            kernel, strides, dilations, pads, lwm_read_u32(params + 4));
    }
    case LW_OP_MAX_POOL: {
        int32_t kernel[2] = {lwm_read_i32(params + 8), lwm_read_i32(params + 12)};
        int32_t strides[2] = {lwm_read_i32(params + 16), lwm_read_i32(params + 20)};
        int32_t pads[4] = {lwm_read_i32(params + 24), lwm_read_i32(params + 28),
                           lwm_read_i32(params + 32), lwm_read_i32(params + 36)};
        return input_count == 1u
                   ? lw_scalar_max_pool2d_f32(inputs[0], output, input_tensors[0]->dimensions,
                                              output_tensor->dimensions, kernel, strides, pads,
                                              lwm_read_u32(params + 40))
                   : LW_STATUS_INVALID_SHAPE;
    }
    case LW_OP_RESIZE: {
        float scales[LW_MAX_DIMS];
        uint32_t scale_count = lwm_read_u16(params + 2);
        if (input_count != 1u || scale_count != input_tensors[0]->rank) {
            return LW_STATUS_INVALID_SHAPE;
        }
        for (index = 0u; index < scale_count; ++index) {
            scales[index] = read_f32(params + 4u + index * 4u);
        }
        return lw_scalar_resize_nearest_f32(inputs[0], output, input_tensors[0]->rank,
                                            input_tensors[0]->dimensions, output_tensor->dimensions,
                                            scales);
    }
    case LW_OP_PAD_REFLECT: {
        int32_t padding[LW_MAX_DIMS];
        uint32_t rank = lwm_read_u16(params + 2u);
        for (index = 0u; index < rank; ++index)
            padding[index] = lwm_read_i32(params + 8u + index * 4u);
        return lw_scalar_pad_reflect_f32(inputs[0], output, rank, input_tensors[0]->dimensions,
                                         output_tensor->dimensions, padding);
    }
    case LW_OP_RESIZE_ALIGN_CORNERS:
        if (lwm_read_u32(params + 12u) == 1u) {
            const int32_t* src = input_tensors[0]->dimensions;
            const int32_t* dst = output_tensor->dimensions;
            uint64_t plane = (uint64_t)(uint32_t)src[2] * (uint32_t)src[3];
            uint64_t planes = (uint64_t)(uint32_t)src[0] * (uint32_t)src[1];
            uint64_t p;
            for (p = 0u; p < planes; ++p) {
                uint32_t y;
                for (y = 0u; y < (uint32_t)dst[2]; ++y) {
                    uint64_t row = (uint64_t)y * (uint32_t)src[2] / (uint32_t)dst[2];
                    uint32_t x;
                    for (x = 0u; x < (uint32_t)dst[3]; ++x) {
                        uint64_t col = (uint64_t)x * (uint32_t)src[3] / (uint32_t)dst[3];
                        *output++ = inputs[0][p * plane + row * (uint32_t)src[3] + col];
                    }
                }
            }
            return LW_STATUS_OK;
        }
        lw_scalar_resize_align_corners_f32(inputs[0], output, input_tensors[0]->dimensions,
                                           output_tensor->dimensions, lwm_read_u32(params + 12u) >= 2u);
        return LW_STATUS_OK;
    case LW_OP_FLOOR:
    case LW_OP_LOG:
    case LW_OP_ABS:
    case LW_OP_NEG:
    case LW_OP_CLIP: {
        uint64_t i, count = tensor_element_count(output_tensor);
        if (op == LW_OP_FLOOR) {
            for (i = 0u; i < count; ++i) output[i] = floorf(inputs[0][i]);
        } else if (op == LW_OP_LOG) {
            for (i = 0u; i < count; ++i) output[i] = logf(inputs[0][i]);
        } else if (op == LW_OP_ABS) {
            for (i = 0u; i < count; ++i) output[i] = fabsf(inputs[0][i]);
        } else if (op == LW_OP_NEG) {
            for (i = 0u; i < count; ++i) output[i] = -inputs[0][i];
        } else {
            float minimum = inputs[1][0], maximum = inputs[2][0];
            for (i = 0u; i < count; ++i) {
                float value = inputs[0][i];
                if (value < minimum) value = minimum;
                if (value > maximum) value = maximum;
                output[i] = value;
            }
        }
        return LW_STATUS_OK;
    }
    case LW_OP_INT64_MOD:
    case LW_OP_F32_MOD:
    case LW_OP_GREATER:
    case LW_OP_LESS:
    case LW_OP_WHERE: {
        const uint8_t* condition = (const uint8_t*)(const void*)inputs[0];
        uint64_t strides[3][LW_MAX_DIMS] = {{0}};
        uint64_t i, count = (op == LW_OP_GREATER || op == LW_OP_LESS) ? output_tensor->byte_size :
                            op == LW_OP_INT64_MOD ? output_tensor->byte_size / sizeof(int64_t) :
                            tensor_element_count(output_tensor);
        uint32_t k;
        if (op == LW_OP_GREATER && tensor_element_count(input_tensors[1]) == 1u) {
            const float threshold = inputs[1][0];
            for (i = 0u; i < count; ++i)
                ((uint8_t*)(void*)output)[i] = (uint8_t)(inputs[0][i] > threshold);
            return LW_STATUS_OK;
        }
        for (k = 0u; k < input_count; ++k) {
            uint32_t axis = input_tensors[k]->rank;
            uint32_t pad = output_tensor->rank - axis;
            uint64_t stride = 1u;
            while (axis != 0u) {
                uint32_t dim = (uint32_t)input_tensors[k]->dimensions[--axis];
                if (dim != 1u) strides[k][axis + pad] = stride;
                stride *= dim;
            }
        }
        /* Resolve Where broadcasting once per mask row. A final stride
         * of zero broadcasts a scalar, a stride of one advances a row. */
        uint32_t outer_rank = output_tensor->rank;
        uint32_t span = 1u;
        if (op == LW_OP_WHERE && outer_rank > 0u)
            span = (uint32_t)output_tensor->dimensions[--outer_rank];
        for (i = 0u; i < count; i += span) {
            uint64_t offset[3] = {0};
            uint64_t remaining = span == 1u ? i : i / span;
            uint32_t axis = outer_rank;
            while (axis != 0u) {
                uint32_t dim = (uint32_t)output_tensor->dimensions[--axis];
                uint64_t coordinate = remaining % dim;
                remaining /= dim;
                for (k = 0u; k < input_count; ++k) offset[k] += coordinate * strides[k][axis];
            }
            if (op == LW_OP_INT64_MOD) {
                int64_t a = ((const int64_t*)(const void*)inputs[0])[offset[0]];
                int64_t b = ((const int64_t*)(const void*)inputs[1])[offset[1]];
                int64_t remainder;
                if (b == 0) return LW_STATUS_INVALID_ARGUMENT;
                remainder = b == -1 ? 0 : a % b;
                if (remainder != 0 && (remainder < 0) != (b < 0)) remainder += b;
                ((int64_t*)(void*)output)[i] = remainder;
            } else if (op == LW_OP_GREATER)
                ((uint8_t*)(void*)output)[i] = (uint8_t)(inputs[0][offset[0]] > inputs[1][offset[1]]);
            else if (op == LW_OP_LESS)
                ((uint8_t*)(void*)output)[i] = (uint8_t)(inputs[0][offset[0]] < inputs[1][offset[1]]);
            else if (op == LW_OP_F32_MOD)
                output[i] = fmodf(inputs[0][offset[0]], inputs[1][offset[1]]);
            else {
                for (uint32_t j = 0; j < span; ++j)
                    output[i + j] = condition[offset[0] + j * strides[0][outer_rank]]
                        ? inputs[1][offset[1] + j * strides[1][outer_rank]]
                        : inputs[2][offset[2] + j * strides[2][outer_rank]];
            }
        }
        return LW_STATUS_OK;
    }
    case LW_OP_CAST: {
        uint64_t i, count = 1u;
        uint32_t axis;
        uint32_t to = lwm_read_u32(params + 4u);
        uint32_t from = input_tensors[0]->dtype;
        const void* source = inputs[0];
        void* destination = output;
        for (axis = 0u; axis < output_tensor->rank; ++axis)
            count *= (uint32_t)output_tensor->dimensions[axis];
        if (from == LW_DTYPE_F32 && to == 1u) {
            if (destination != source) memcpy(destination, source, (size_t)count * sizeof(float));
            return LW_STATUS_OK;
        }
        if (from == LW_DTYPE_U8 && to == 1u) {
            for (i = 0; i < count; ++i) output[i] = (float)((const uint8_t*)source)[i];
            return LW_STATUS_OK;
        }
        if (from == LW_DTYPE_F32 && to == 9u) {
            for (i = 0; i < count; ++i) ((uint8_t*)destination)[i] = (uint8_t)(inputs[0][i] != 0.0f);
            return LW_STATUS_OK;
        }
        if (from == LW_DTYPE_U8 && to == 6u) {
            for (i = 0; i < count; ++i) ((int32_t*)destination)[i] = ((const uint8_t*)source)[i];
            return LW_STATUS_OK;
        }
        if (from == LW_DTYPE_I32 && to == 1u) {
            for (i = 0; i < count; ++i) output[i] = (float)((const int32_t*)source)[i];
            return LW_STATUS_OK;
        }
        for (i = 0u; i < count; ++i) {
            int64_t integer = 0;
            float value;
            if (from == LW_DTYPE_F32) {
                value = inputs[0][i];
            } else {
                if (from == LW_DTYPE_I64) integer = ((const int64_t*)source)[i];
                else if (from == LW_DTYPE_I32) integer = ((const int32_t*)source)[i];
                else integer = ((const uint8_t*)source)[i];
                value = (float)integer;
            }
            if (to == 1u) output[i] = value;
            else if (to == 9u) ((uint8_t*)destination)[i] = (uint8_t)(value != 0.0f);
            else {
                if (from == LW_DTYPE_F32) {
                    double lower = to == 6u ? -2147483648.0 : -9223372036854775808.0;
                    double upper = -lower;
                    if (!(value >= lower && value < upper))
                        return LW_STATUS_UNSUPPORTED;
                    integer = (int64_t)value;
                }
                if (to == 6u) {
                    uint32_t bits = (uint32_t)integer;
                    memcpy((uint8_t*)destination + i * sizeof(bits), &bits, sizeof(bits));
                } else ((int64_t*)destination)[i] = integer;
            }
        }
        return LW_STATUS_OK;
    }
    case LW_OP_EXPAND: {
        uint32_t dtype = output_tensor->dtype;
        uint32_t item_size = dtype == LW_DTYPE_I64 ? 8u : dtype == LW_DTYPE_U8 ? 1u : 4u;
        uint64_t i, count = output_tensor->byte_size / item_size;
        uint32_t rank = input_tensors[0]->rank;
        uint32_t pad = output_tensor->rank - rank;
        /* ONNX Expand of a scalar repeats its exact bit pattern. */
        if (input_tensors[0]->byte_size == item_size && count != 0u) {
            uint8_t* bytes = (uint8_t*)(void*)output;
            memcpy(bytes, inputs[0], item_size);
            for (i = 1u; i < count; i *= 2u) {
                uint64_t run = i < count - i ? i : count - i;
                memcpy(bytes + i * item_size, bytes, (size_t)(run * item_size));
            }
            return LW_STATUS_OK;
        }
        for (i = 0u; i < count; ++i) {
            uint64_t remaining = i, offset = 0u, stride = 1u;
            uint32_t axis = output_tensor->rank;
            while (axis > pad) {
                uint32_t size = (uint32_t)output_tensor->dimensions[--axis];
                uint32_t input_size = (uint32_t)input_tensors[0]->dimensions[axis - pad];
                if (input_size != 1u) offset += (remaining % size) * stride;
                remaining /= size;
                stride *= input_size;
            }
            memcpy((uint8_t*)(void*)output + i * item_size,
                   (const uint8_t*)(const void*)inputs[0] + offset * item_size, item_size);
        }
        return LW_STATUS_OK;
    }
    case LW_OP_LAYER_NORMALIZATION: {
        uint32_t width;
        uint64_t rows, row;
        float epsilon = read_f32(params + 8u);
        if ((input_count != 2u && input_count != 3u) || output_tensor->rank == 0u)
            return LW_STATUS_INVALID_SHAPE;
        width = (uint32_t)output_tensor->dimensions[output_tensor->rank - 1u];
        rows = tensor_element_count(output_tensor) / width;
        for (row = 0u; row < rows; ++row) {
            const float* x = inputs[0] + row * width;
            float* y = output + row * width;
            double mean = 0.0, variance = 0.0;
            float inverse;
            uint32_t i;
            for (i = 0u; i < width; ++i) mean += x[i];
            mean /= width;
            for (i = 0u; i < width; ++i) {
                double delta = x[i] - mean;
                variance += delta * delta;
            }
            inverse = (float)(1.0 / sqrt(variance / width + epsilon));
            for (i = 0u; i < width; ++i) {
                float bias = input_count == 3u ? inputs[2][i] : 0.0f;
                y[i] = (float)(x[i] - mean) * inverse * inputs[1][i] + bias;
            }
        }
        return LW_STATUS_OK;
    }
    case LW_OP_HARD_SWISH: {
        uint64_t i;
        uint64_t count;
        if (input_count != 1u) return LW_STATUS_INVALID_SHAPE;
        count = tensor_element_count(input_tensors[0]);
        for (i = 0u; i < count; ++i) {
            const float value = inputs[0][i];
            const float gate = value * (1.0f / 6.0f) + 0.5f;
            output[i] = value * (gate < 0.0f ? 0.0f : (gate > 1.0f ? 1.0f : gate));
        }
        return LW_STATUS_OK;
    }
    case LW_OP_GRID_SAMPLE:
        if (input_count != 2u) return LW_STATUS_INVALID_SHAPE;
        lw_scalar_grid_sample_zeros_f32(inputs[0], inputs[1], output,
            input_tensors[0]->dimensions, output_tensor->dimensions, lwm_read_u32(params + 4u));
        return LW_STATUS_OK;
    case LW_OP_SIGMOID: {
        if (input_count != 1u) return LW_STATUS_INVALID_SHAPE;
        uint64_t count = tensor_element_count(input_tensors[0]);
        if (session->document_kernels && session->intra_op_thread_count > 1u && count >= 65536u) {
            sigmoid_task task = {inputs[0], output, count, {LW_STATUS_OK}};
            uint32_t workers = session->intra_op_thread_count;
            lw_thread_pool_run(session->thread_pool, workers, sigmoid_range, &task);
            for (uint32_t w = 0; w < workers; ++w)
                if (task.status[w] != LW_STATUS_OK) return task.status[w];
            return LW_STATUS_OK;
        }
        return lw_scalar_sigmoid_f32(inputs[0], output, count);
    }
    case LW_OP_SQRT:
        return input_count == 1u ? lw_scalar_sqrt_f32(inputs[0], output,
                                                      tensor_element_count(input_tensors[0]))
                                 : LW_STATUS_INVALID_SHAPE;
    case LW_OP_SLICE: {
        int32_t starts[LW_MAX_DIMS];
        int32_t ends[LW_MAX_DIMS];
        int32_t axes[LW_MAX_DIMS];
        int32_t steps[LW_MAX_DIMS];
        uint32_t slice_count = lwm_read_u16(params + 2u);
        uint32_t slice_index;
        if (input_count != 1u || slice_count == 0u || slice_count > LW_MAX_DIMS) {
            return LW_STATUS_INVALID_SHAPE;
        }
        for (slice_index = 0u; slice_index < slice_count; ++slice_index) {
            starts[slice_index] = lwm_read_i32(params + 4u + slice_index * 4u);
            ends[slice_index] = lwm_read_i32(params + 36u + slice_index * 4u);
            axes[slice_index] = lwm_read_i32(params + 68u + slice_index * 4u);
            steps[slice_index] = lwm_read_i32(params + 100u + slice_index * 4u);
        }
        return lw_scalar_slice_f32(inputs[0], output, input_tensors[0]->rank,
                                   input_tensors[0]->dimensions, output_tensor->dimensions,
                                   slice_count, starts, ends, axes, steps);
    }
    default:
        return LW_STATUS_UNSUPPORTED;
    }
}

const float* lw_executor_tensor_input_data(const lw_session* session,
                                          uint32_t tensor_index,
                                          uint32_t graph_input_index,
                                          const float* graph_input) {
    if (session == NULL || session->model == NULL || session->tensors == NULL ||
        tensor_index >= session->model->info.tensor_count) {
        return NULL;
    }
    return tensor_input_data(session, tensor_index, graph_input_index, graph_input);
}

float* lw_executor_tensor_output_data(lw_session* session, uint32_t tensor_index) {
    if (session == NULL || session->model == NULL || session->tensors == NULL ||
        tensor_index >= session->model->info.tensor_count) {
        return NULL;
    }
    return tensor_output_data(session, tensor_index);
}

lw_status lw_executor_dispatch_node_f32(lw_session* session, uint32_t node_index,
                                        uint32_t graph_input_index,
                                        const float* graph_input,
                                        lw_execution_profile* profile) {
    const uint8_t* node;
    if (session == NULL || session->model == NULL ||
        node_index >= session->model->info.node_count) {
        return LW_STATUS_INVALID_ARGUMENT;
    }
    node = session->model->bytes + (size_t)session->model->node_offset +
           (size_t)node_index * LWM_V0_NODE_SIZE;
    return dispatch_node(session, node, node_index, graph_input_index, graph_input,
                         session->cpu.simd, profile);
}
static int match_gelu(lw_session* session, uint32_t node_index, uint32_t graph_input_index,
                           const float* graph_input, const float** gelu_input, float** gelu_output,
                           uint64_t* element_count) {
    lw_fused_gelu_match match;
    uint32_t index;
    const lw_runtime_tensor* source;
    const lw_runtime_tensor* output;
#if defined(LW_EXPERIMENTAL_FUSION_MEMORY)
    if (lw_simd_level_is_avx2(session->cpu.simd) &&
        !lw_execution_plan_is_fused_gelu_start(session, node_index)) {
        return 0;
    }
#endif
    if (!lw_match_fused_gelu(session, node_index, &match)) {
        return 0;
    }
    /* Every skipped temporary must be private to this chain.  Otherwise a
     * later node could observe a value that the fused execution never wrote. */
    for (index = 0u; index < 4u; ++index) {
        if (session->tensors[match.outputs[index]].last_use_node !=
            (int32_t)(node_index + index + 1u)) {
            return 0;
        }
    }
    source = &session->tensors[match.inputs[0][0]];
    output = &session->tensors[match.outputs[4]];
    if (source->dtype != LW_DTYPE_F32 || output->dtype != LW_DTYPE_F32 || source->byte_size == 0u ||
        source->byte_size != output->byte_size) {
        return 0;
    }
    for (index = 0u; index < 4u; ++index) {
        const lw_runtime_tensor* temporary = &session->tensors[match.outputs[index]];
        if (temporary->dtype != LW_DTYPE_F32 || temporary->byte_size != source->byte_size) {
            return 0;
        }
    }
    *gelu_input = tensor_input_data(session, match.inputs[0][0], graph_input_index, graph_input);
    *gelu_output = tensor_output_data(session, match.outputs[4]);
    *element_count = source->byte_size / sizeof(float);
    return *gelu_input != NULL && *gelu_output != NULL;
}

typedef struct lw_gelu_task {
    const float* input;
    float* output;
    uint64_t count;
} lw_gelu_task;

static void execute_gelu_slice(void* opaque, uint32_t worker, uint32_t workers) {
    const lw_gelu_task* task = (const lw_gelu_task*)opaque;
    /* Keep vector groups and the scalar tail independent of worker count. */
    const uint64_t size = (task->count / workers) & ~UINT64_C(3);
    const uint64_t begin = size * worker;
    const uint64_t end = worker + 1u == workers ? task->count : begin + size;
    lw_neon_gelu_f32(task->input + (size_t)begin, task->output + (size_t)begin, end - begin);
}

static void execute_neon_gelu(lw_session* session, const float* input, float* output,
                              uint64_t count) {
    const uint64_t minimum_elements_per_worker = 16384u;
    const uintptr_t source = (uintptr_t)input;
    const uintptr_t destination = (uintptr_t)output;
    const uintptr_t distance = source <= destination ? destination - source : source - destination;
    const uint64_t useful_workers = count / minimum_elements_per_worker;
    uint32_t workers;
    lw_thread_pool* pool;
    lw_gelu_task task = {input, output, count};
    /* A partially overlapping arena range needs the serial directional walk. */
    if (useful_workers < 2u || (distance != 0u && distance / sizeof(float) < count)) {
        lw_neon_gelu_f32(input, output, count);
        return;
    }
    pool = lw_session_execution_pool(session, &workers);
    if (useful_workers < workers) {
        workers = (uint32_t)useful_workers;
    }
    lw_thread_pool_run(pool, workers, execute_gelu_slice, &task);
}

static uint32_t profile_conv_class(const lw_session* session, const uint8_t* node) {
    const lw_model* model = session->model;
    uint64_t param_offset = lwm_read_u64(node + 56);
    const uint8_t* params = model->bytes + (size_t)param_offset;
    const lw_runtime_tensor* input = &session->tensors[lwm_read_u32(node + 8u)];
    const lw_runtime_tensor* weights = &session->tensors[lwm_read_u32(node + 12u)];
    int32_t kernel_height = lwm_read_i32(params + 8u);
    int32_t kernel_width = lwm_read_i32(params + 12u);
    int32_t stride_height = lwm_read_i32(params + 16u);
    int32_t stride_width = lwm_read_i32(params + 20u);
    uint32_t group = lwm_read_u32(params + 4u);

    if (kernel_height == 1 && kernel_width == 1) {
        return LW_EXECUTION_PROFILE_CONV_1X1;
    }
    if (kernel_height == 3 && kernel_width == 3 && input->rank == 4u && weights->rank == 4u &&
        input->dimensions[1] > 0 && group == (uint32_t)input->dimensions[1] &&
        weights->dimensions[0] == input->dimensions[1]) {
        return LW_EXECUTION_PROFILE_CONV_DEPTHWISE_3X3;
    }
    if (kernel_height == 3 && kernel_width == 3 && stride_height == 2 && stride_width == 2) {
        return LW_EXECUTION_PROFILE_CONV_STRIDE2_3X3;
    }
    if (kernel_height == 3 && kernel_width == 3) {
        return LW_EXECUTION_PROFILE_CONV_3X3;
    }
    return LW_EXECUTION_PROFILE_CONV_OTHER;
}

static void profile_fused_gelu(lw_execution_profile* profile, const lw_session* session,
                               uint32_t first_node_index, uint64_t elapsed) {
    uint32_t offset;
    if (profile == NULL) {
        return;
    }
    if (profile->fused_gelu_invocations != UINT64_MAX) {
        ++profile->fused_gelu_invocations;
    }
    /* The public profile schema has no fused-GELU operator. Attribute the
     * combined work to Erf and retain one invocation for every semantic node;
     * one-nanosecond placeholders keep existing per-node coverage checks useful. */
    for (offset = 0u; offset < 5u; ++offset) {
        uint32_t node_index = first_node_index + offset;
        const uint8_t* node = session->model->bytes + (size_t)session->model->node_offset +
                              (size_t)node_index * LWM_V0_NODE_SIZE;
        uint32_t operation = (uint32_t)lwm_read_u16(node);
        uint64_t node_elapsed = offset == 1u ? (elapsed == 0u ? 1u : elapsed) : 1u;
        if (operation < LW_EXECUTION_PROFILE_OPERATOR_CAPACITY &&
            profile->operator_nanoseconds[operation] <= UINT64_MAX - node_elapsed &&
            profile->operator_invocations[operation] != UINT64_MAX) {
            profile->operator_nanoseconds[operation] += node_elapsed;
            profile->operator_invocations[operation] += 1u;
        }
        if (node_index < LW_EXECUTION_PROFILE_NODE_CAPACITY &&
            profile->node_nanoseconds[node_index] <= UINT64_MAX - node_elapsed &&
            profile->node_invocations[node_index] != UINT64_MAX) {
            profile->node_nanoseconds[node_index] += node_elapsed;
            profile->node_invocations[node_index] += 1u;
        }
    }
}

#if defined(LW_EXPERIMENTAL_PREPARED_EXECUTION)
static lw_status execute_bound_conv1x1(lw_session* session, const lw_bound_node* bound,
                                       uint32_t graph_input_index, const float* graph_input,
                                       lw_execution_profile* profile) {
    const lw_bound_conv1x1* conv = &bound->data.conv1x1;
    const lw_runtime_tensor* input_tensor = &session->tensors[conv->input_index];
    const lw_runtime_tensor* output_tensor = &session->tensors[conv->output_index];
    const float* input = tensor_input_data(session, conv->input_index, graph_input_index, graph_input);
    const float* bias = conv->bias_index == UINT32_MAX
                           ? NULL
                           : tensor_input_data(session, conv->bias_index, graph_input_index, graph_input);
    float* output = tensor_output_data(session, conv->output_index);
    int32_t weight_dimensions[4] = {output_tensor->dimensions[1], input_tensor->dimensions[1], 1, 1};
    int32_t kernel[2] = {1, 1};
    int32_t strides[2] = {1, 1};
    int32_t dilations[2] = {1, 1};
    int32_t pads[4] = {0, 0, 0, 0};
    lw_status status;

    if (input == NULL || output == NULL || conv->kernel == NULL ||
        input_tensor->dtype != LW_DTYPE_F32 || output_tensor->dtype != LW_DTYPE_F32 ||
        (conv->bias_index != UINT32_MAX && bias == NULL)) {
        return LW_STATUS_UNSUPPORTED;
    }
    status = dispatch_parallel_conv(
        session, input, conv->packed_weights, bias, output, input_tensor->dimensions,
        weight_dimensions, output_tensor->dimensions, kernel, strides, dilations, pads, 1u,
        LW_PREPARED_CONSTANT_CONV1X1_PACKED4, conv->kernel, NULL, profile);
    if (status == LW_STATUS_OK) {
        return LW_STATUS_OK;
    }
    conv->kernel(input, conv->packed_weights, bias, output,
                 input_tensor->dimensions, output_tensor->dimensions);
    return LW_STATUS_OK;
}
static lw_status execute_bound_conv3x3(lw_session* session, const lw_bound_node* bound,
                                       uint32_t graph_input_index, const float* graph_input,
                                       lw_execution_profile* profile) {
    const lw_bound_conv3x3* conv = &bound->data.conv3x3;
    const lw_runtime_tensor* input_tensor = &session->tensors[conv->input_index];
    const lw_runtime_tensor* output_tensor = &session->tensors[conv->output_index];
    const float* input = tensor_input_data(session, conv->input_index, graph_input_index, graph_input);
    const float* bias = conv->bias_index == UINT32_MAX
                           ? NULL
                           : tensor_input_data(session, conv->bias_index, graph_input_index, graph_input);
    float* output = tensor_output_data(session, conv->output_index);
    int32_t weight_dimensions[4] = {output_tensor->dimensions[1], input_tensor->dimensions[1], 3, 3};
    int32_t kernel[2] = {3, 3};
    int32_t strides[2] = {2, 2};
    int32_t dilations[2] = {1, 1};
    int32_t pads[4] = {1, 1, 1, 1};
    lw_status status;

    if (input == NULL || output == NULL || conv->kernel == NULL ||
        input_tensor->dtype != LW_DTYPE_F32 || output_tensor->dtype != LW_DTYPE_F32 ||
        (conv->bias_index != UINT32_MAX && bias == NULL)) {
        return LW_STATUS_UNSUPPORTED;
    }
    status = dispatch_parallel_conv(
        session, input, conv->packed_weights, bias, output, input_tensor->dimensions,
        weight_dimensions, output_tensor->dimensions, kernel, strides, dilations, pads, 1u,
        LW_PREPARED_CONSTANT_CONV3X3_STRIDE2_PACKED8, NULL, conv->kernel, profile);
    if (status == LW_STATUS_OK) {
        return LW_STATUS_OK;
    }
    conv->kernel(input, conv->packed_weights, bias, output,
                 input_tensor->dimensions, output_tensor->dimensions);
    return LW_STATUS_OK;
}

#endif

/* Execute one semantic node through the strongest legacy path available.  The
 * Hybrid executor uses this bridge whenever an NHWC implementation is not
 * proven for the current node. */
lw_status lw_executor_execute_best_node_f32(lw_session* session, uint32_t node_index,
                                            uint32_t graph_input_index,
                                            const float* graph_input,
                                            lw_execution_profile* profile,
                                            uint32_t* consumed_nodes) {
    const uint8_t* node;
    uint32_t operation;
    if (consumed_nodes != NULL) {
        *consumed_nodes = 1u;
    }
    if (session == NULL || session->model == NULL ||
        node_index >= session->model->info.node_count) {
        return LW_STATUS_INVALID_ARGUMENT;
    }
    node = session->model->bytes + (size_t)session->model->node_offset +
           (size_t)node_index * LWM_V0_NODE_SIZE;
    operation = (uint32_t)lwm_read_u16(node);
    if (lw_simd_level_is_avx2(session->cpu.simd) && operation == LW_OP_DIV) {
        const float* gelu_input;
        float* gelu_output;
        uint64_t element_count;
        if (match_gelu(session, node_index, graph_input_index, graph_input,
                       &gelu_input, &gelu_output, &element_count)) {
            lw_avx2_gelu_f32(gelu_input, gelu_output, element_count);
            if (consumed_nodes != NULL) {
                *consumed_nodes = 5u;
            }
            return LW_STATUS_OK;
        }
    }
#if defined(LW_EXPERIMENTAL_PREPARED_EXECUTION)
    if (session->execution_nodes != NULL && node_index < session->execution_node_count) {
        const lw_bound_node* bound = &session->execution_nodes[node_index];
        if (bound->execution_kind == LW_BOUND_EXEC_CONV1X1_PACKED) {
            return execute_bound_conv1x1(session, bound, graph_input_index, graph_input, profile);
        }
        if (bound->execution_kind == LW_BOUND_EXEC_CONV3X3_PACKED) {
            return execute_bound_conv3x3(session, bound, graph_input_index, graph_input, profile);
        }
    }
#endif
    return dispatch_node(session, node, node_index, graph_input_index, graph_input,
                         session->cpu.simd, profile);
}
static lw_status execute_session_nodes_f32(lw_session* session, const float* input,
                                           uint64_t input_element_count, uint32_t node_limit,
                                           lw_execution_profile* profile, lw_error* error) {
    const lw_model* model;
    uint32_t graph_input_index;
    uint32_t node_index;
    lw_simd_level simd_level;
    lw_status status;
    char message[LW_ERROR_MESSAGE_CAPACITY];

    if (session == NULL || input == NULL) {
        lw_set_error(error, LW_STATUS_INVALID_ARGUMENT, "session and input are required");
        return LW_STATUS_INVALID_ARGUMENT;
    }
    model = session->model;
    /* The session stores one CPU capability snapshot for the complete run. */
    simd_level = session->cpu.simd;
    if (model->info.input_count != 1u && session->bound_graph_inputs == NULL) {
        lw_set_error(error, LW_STATUS_UNSUPPORTED, "executor requires bound graph inputs");
        return LW_STATUS_UNSUPPORTED;
    }
    graph_input_index = lwm_read_u32(model->bytes + (size_t)model->input_offset);
    if (session->tensors[graph_input_index].dtype != LW_DTYPE_F32 ||
        input_element_count != tensor_element_count(&session->tensors[graph_input_index]) ||
        node_limit > model->info.node_count) {
        lw_set_error(error, LW_STATUS_INVALID_SHAPE, "input shape or node limit is invalid");
        return LW_STATUS_INVALID_SHAPE;
    }
    profile_layout_candidate_nodes(profile, session, node_limit);
    for (node_index = 0u; node_index < node_limit; ++node_index) {
        const uint8_t* node =
            model->bytes + (size_t)model->node_offset + (size_t)node_index * LWM_V0_NODE_SIZE;
        uint32_t operation = (uint32_t)lwm_read_u16(node);
        uint64_t started = 0u;
        if (operation == LW_OP_DIV && node_limit - node_index >= 5u &&
            (lw_simd_level_is_avx2(simd_level) || lw_simd_level_is_neon(simd_level))) {
            const float* gelu_input;
            float* gelu_output;
            uint64_t gelu_element_count;
            if (match_gelu(session, node_index, graph_input_index, input, &gelu_input,
                           &gelu_output, &gelu_element_count)) {
                uint64_t elapsed = 0u;
                if (profile != NULL) {
                    started = profile->clock(profile->clock_context);
                }
                if (lw_simd_level_is_avx2(simd_level)) {
                    lw_avx2_gelu_f32(gelu_input, gelu_output, gelu_element_count);
                } else {
                    execute_neon_gelu(session, gelu_input, gelu_output, gelu_element_count);
                }
                if (profile != NULL) {
                    uint64_t finished = profile->clock(profile->clock_context);
                    if (finished >= started) {
                        elapsed = finished - started;
                    }
                }
                profile_fused_gelu(profile, session, node_index, elapsed);
                node_index += 4u;
                continue;
            }
        }
        if (profile != NULL) {
            started = profile->clock(profile->clock_context);
        }
#if defined(LW_EXPERIMENTAL_PREPARED_EXECUTION)
        if (session->execution_nodes != NULL && node_index < session->execution_node_count &&
            session->execution_nodes[node_index].execution_kind == LW_BOUND_EXEC_CONV1X1_PACKED) {
            status = execute_bound_conv1x1(session, &session->execution_nodes[node_index],
                                          graph_input_index, input, profile);
        } else if (session->execution_nodes != NULL &&
                   node_index < session->execution_node_count &&
                   session->execution_nodes[node_index].execution_kind == LW_BOUND_EXEC_CONV3X3_PACKED) {
            status = execute_bound_conv3x3(session, &session->execution_nodes[node_index],
                                          graph_input_index, input, profile);
        } else {
            status = dispatch_node(session, node, node_index, graph_input_index, input,
                                   simd_level, profile);
            if (profile != NULL && profile->generic_node_invocations != UINT64_MAX) {
                ++profile->generic_node_invocations;
            }
        }
        if (profile != NULL && session->execution_nodes != NULL &&
            node_index < session->execution_node_count &&
            session->execution_nodes[node_index].execution_kind != LW_BOUND_EXEC_GENERIC) {
            if (profile->prepared_binding_lookups != UINT64_MAX) {
                ++profile->prepared_binding_lookups;
            }
            if (profile->prepared_binding_hits != UINT64_MAX) {
                ++profile->prepared_binding_hits;
            }
            if (profile->prepared_node_invocations != UINT64_MAX) {
                ++profile->prepared_node_invocations;
            }
            if (session->execution_nodes[node_index].execution_kind == LW_BOUND_EXEC_CONV1X1_PACKED) {
                if (profile->prepared_conv1x1_invocations != UINT64_MAX) {
                    ++profile->prepared_conv1x1_invocations;
                }
                if (profile->packed_conv1x1_invocations != UINT64_MAX) {
                    ++profile->packed_conv1x1_invocations;
                }
            } else {
                if (profile->prepared_conv3x3_invocations != UINT64_MAX) {
                    ++profile->prepared_conv3x3_invocations;
                }
                if (profile->packed_conv3x3_stride2_invocations != UINT64_MAX) {
                    ++profile->packed_conv3x3_stride2_invocations;
                }
            }
        }
#else
        status =
            dispatch_node(session, node, node_index, graph_input_index, input, simd_level, profile);
#endif
        if (profile != NULL && operation < LW_EXECUTION_PROFILE_OPERATOR_CAPACITY) {
            uint64_t finished = profile->clock(profile->clock_context);
            if (finished >= started) {
                uint64_t elapsed = finished - started;
                if (profile->operator_nanoseconds[operation] <= UINT64_MAX - elapsed &&
                    profile->operator_invocations[operation] != UINT64_MAX) {
                    profile->operator_nanoseconds[operation] += elapsed;
                    profile->operator_invocations[operation] += 1u;
                }
                if (node_index < LW_EXECUTION_PROFILE_NODE_CAPACITY &&
                    profile->node_nanoseconds[node_index] <= UINT64_MAX - elapsed &&
                    profile->node_invocations[node_index] != UINT64_MAX) {
                    profile->node_nanoseconds[node_index] += elapsed;
                    profile->node_invocations[node_index] += 1u;
                }
                if (operation == LW_OP_CONV) {
                    uint32_t conv_class = profile_conv_class(session, node);
                    if (profile->conv_class_nanoseconds[conv_class] <= UINT64_MAX - elapsed &&
                        profile->conv_class_invocations[conv_class] != UINT64_MAX) {
                        profile->conv_class_nanoseconds[conv_class] += elapsed;
                        profile->conv_class_invocations[conv_class] += 1u;
                    }
                }
                if (operation == LW_OP_TRANSPOSE && status == LW_STATUS_OK) {
                    uint32_t output_index = lwm_read_u32(node + 40u);
                    uint64_t bytes = output_index < session->model->info.tensor_count
                                         ? session->tensors[output_index].byte_size
                                         : 0u;
                    profile_add_layout_value(&profile->layout_transform_nanoseconds, elapsed);
                    if (profile->layout_transform_invocations != UINT64_MAX) {
                        ++profile->layout_transform_invocations;
                    }
                    profile_add_layout_value(&profile->layout_transform_bytes, bytes);
                }
            }
        }
        if (status != LW_STATUS_OK) {
#if defined(_MSC_VER)
            (void)sprintf_s(message, sizeof(message), "node %u (operator %u) failed: %s",
                            node_index, (uint32_t)lwm_read_u16(node), lw_status_string(status));
#else
            (void)snprintf(message, sizeof(message), "node %u (operator %u) failed: %s", node_index,
                           (uint32_t)lwm_read_u16(node), lw_status_string(status));
#endif
            lw_set_error(error, status, message);
            return status;
        }
    }
    lw_set_error(error, LW_STATUS_OK, "");
    return LW_STATUS_OK;
}

static lw_status execute_session_f32(lw_session* session, const float* input,
                                     uint64_t input_element_count, float* output,
                                     uint64_t output_element_count, lw_execution_profile* profile,
                                     lw_error* error) {
    uint32_t graph_output_index;
    lw_status status;
    if (session == NULL || input == NULL || output == NULL) {
        lw_set_error(error, LW_STATUS_INVALID_ARGUMENT, "session, input, and output are required");
        return LW_STATUS_INVALID_ARGUMENT;
    }
    if (session->model->info.output_count != 1u) {
        lw_set_error(error, LW_STATUS_UNSUPPORTED, "single-output execution requires one graph output");
        return LW_STATUS_UNSUPPORTED;
    }
    graph_output_index = lwm_read_u32(session->model->bytes +
                                      (size_t)session->model->output_offset);
    if (session->tensors[graph_output_index].dtype != LW_DTYPE_F32 ||
        output_element_count != tensor_element_count(&session->tensors[graph_output_index])) {
        lw_set_error(error, LW_STATUS_INVALID_SHAPE,
                     "output element count does not match the session");
        return LW_STATUS_INVALID_SHAPE;
    }
    status = execute_session_nodes_f32(session, input, input_element_count,
                                       session->model->info.node_count, profile, error);
    if (status != LW_STATUS_OK) {
        return status;
    }
    memcpy(output, tensor_output_data(session, graph_output_index),
           (size_t)session->tensors[graph_output_index].byte_size);
    lw_set_error(error, LW_STATUS_OK, "");
    return LW_STATUS_OK;
}

lw_status lw_session_run_outputs_f32(lw_session* session, const float* input,
                                     uint64_t input_count, float* const* outputs,
                                     const uint64_t* output_elements, uint32_t output_count,
                                     lw_error* error) {
    const lw_model* model;
    uint32_t input_index;
    uint32_t i;
    lw_status status;
    if (session == NULL || input == NULL || outputs == NULL || output_elements == NULL) {
        lw_set_error(error, LW_STATUS_INVALID_ARGUMENT, "session, input and output buffers are required");
        return LW_STATUS_INVALID_ARGUMENT;
    }
    model = session->model;
    if (output_count != model->info.output_count || output_count == 0u) {
        lw_set_error(error, LW_STATUS_INVALID_SHAPE, "output buffer count does not match graph");
        return LW_STATUS_INVALID_SHAPE;
    }
    input_index = lwm_read_u32(model->bytes + (size_t)model->input_offset);
    for (i = 0u; i < output_count; ++i) {
        uint32_t index = lwm_read_u32(model->bytes + (size_t)model->output_offset + (size_t)i * 4u);
        const lw_runtime_tensor* tensor = &session->tensors[index];
        if (outputs[i] == NULL || tensor->dtype != LW_DTYPE_F32 ||
            output_elements[i] != tensor_element_count(tensor) ||
            tensor_input_data(session, index, input_index, input) == NULL) {
            lw_set_error(error, LW_STATUS_INVALID_SHAPE, "output buffer does not match graph tensor");
            return LW_STATUS_INVALID_SHAPE;
        }
    }
    status = execute_session_nodes_f32(session, input, input_count, model->info.node_count, NULL, error);
    if (status != LW_STATUS_OK) return status;
    for (i = 0u; i < output_count; ++i) {
        uint32_t index = lwm_read_u32(model->bytes + (size_t)model->output_offset + (size_t)i * 4u);
        memcpy(outputs[i], tensor_input_data(session, index, input_index, input),
               (size_t)session->tensors[index].byte_size);
    }
    return LW_STATUS_OK;
}

static int ctc_greedy_tail(const lw_session* session, uint32_t time_steps,
                           uint32_t class_count, uint32_t* logits_index) {
    const lw_model* model;
    const uint8_t* node;
    const uint8_t* params;
    const lw_runtime_tensor* logits;
    const lw_runtime_tensor* output;
    uint32_t graph_output_index;
    uint32_t input_index;
    uint32_t output_index;
    uint32_t index;
    int32_t axis;
    if (session == NULL || time_steps == 0u || class_count == 0u) {
        return 0;
    }
    model = session->model;
    if (model->info.input_count != 1u || model->info.output_count != 1u ||
        model->info.node_count == 0u) {
        return 0;
    }
    /* This is deliberately a structural check rather than a model-name
     * special case. Unsupported or multi-output graphs retain the generic
     * executor and complete probability tensor. */
    node = model->bytes + (size_t)model->node_offset +
           (size_t)(model->info.node_count - 1u) * LWM_V0_NODE_SIZE;
    if (lwm_read_u16(node) != LW_OP_SOFTMAX || lwm_read_u16(node + 2u) != 1u ||
        lwm_read_u16(node + 4u) != 1u) {
        return 0;
    }
    input_index = lwm_read_u32(node + 8u);
    output_index = lwm_read_u32(node + 40u);
    graph_output_index = lwm_read_u32(model->bytes + (size_t)model->output_offset);
    if (output_index != graph_output_index) {
        return 0;
    }
    logits = &session->tensors[input_index];
    output = &session->tensors[output_index];
    if (logits->dtype != LW_DTYPE_F32 || output->dtype != LW_DTYPE_F32 || logits->rank < 2u ||
        logits->rank != output->rank || logits->last_use_node != (int32_t)(model->info.node_count - 1u) ||
        tensor_element_count(output) != (uint64_t)time_steps * class_count ||
        logits->dimensions[logits->rank - 1u] != (int32_t)class_count) {
        return 0;
    }
    for (index = 0u; index < logits->rank; ++index) {
        if (logits->dimensions[index] != output->dimensions[index]) {
            return 0;
        }
    }
    params = model->bytes + (size_t)lwm_read_u64(node + 56u);
    axis = lwm_read_i32(params + 4u);
    if (axis < 0) {
        axis += (int32_t)logits->rank;
    }
    if (axis != (int32_t)logits->rank - 1) {
        return 0;
    }
    if (logits_index != NULL) {
        *logits_index = input_index;
    }
    return 1;
}

int lw_session_supports_ctc_greedy_f32(const lw_session* session, uint32_t time_steps,
                                       uint32_t class_count) {
    return ctc_greedy_tail(session, time_steps, class_count, NULL);
}

typedef struct lw_packed_ctc_projection {
    uint32_t matmul_node_index;
    uint32_t add_node_index;
    const float* activation;
    const float* packed_weights;
    const float* bias;
    float* logits;
    uint32_t rows;
    uint32_t inner_dimension;
    uint32_t columns;
} lw_packed_ctc_projection;

static void execute_neon_projection_slice(void* opaque, uint32_t worker, uint32_t workers) {
    const lw_packed_ctc_projection* projection = (const lw_packed_ctc_projection*)opaque;
    const uint32_t begin = (uint32_t)((uint64_t)projection->rows * worker / workers);
    const uint32_t end = (uint32_t)((uint64_t)projection->rows * (worker + 1u) / workers);
    lw_neon_packed_matmul_shared_f32(
        projection->activation + (size_t)begin * projection->inner_dimension,
        projection->packed_weights, projection->bias,
        projection->logits + (size_t)begin * projection->columns, 1u, end - begin,
        projection->inner_dimension, projection->columns);
}

static int match_packed_ctc_projection(lw_session* session, const float* graph_input,
                                       uint32_t logits_index, uint32_t time_steps,
                                       uint32_t class_count, lw_execution_profile* profile,
                                       lw_packed_ctc_projection* projection) {
    const lw_model* model = session->model;
    uint32_t matmul_node_index;
    uint32_t add_node_index;
    const uint8_t* matmul_node;
    const uint8_t* add_node;
    uint32_t matmul_input_index;
    uint32_t weights_index;
    uint32_t matmul_output_index;
    uint32_t bias_index;
    const lw_runtime_tensor* activation;
    const lw_runtime_tensor* weights;
    const lw_runtime_tensor* matmul_output;
    const lw_runtime_tensor* bias;
    const lw_prepared_constant* prepared;
    uint32_t graph_input_index;
    if (projection == NULL || model->info.node_count < 3u ||
        (!lw_simd_level_is_avx2(session->cpu.simd) && !lw_simd_level_is_neon(session->cpu.simd)) ||
        session->prepared_constants == NULL ||
        session->packed_weights == NULL) {
        return 0;
    }
    matmul_node_index = model->info.node_count - 3u;
    add_node_index = model->info.node_count - 2u;
    matmul_node = model->bytes + (size_t)model->node_offset +
                  (size_t)matmul_node_index * LWM_V0_NODE_SIZE;
    add_node = model->bytes + (size_t)model->node_offset +
               (size_t)add_node_index * LWM_V0_NODE_SIZE;
    if (lwm_read_u16(matmul_node) != LW_OP_MATMUL ||
        lwm_read_u16(matmul_node + 2u) != 2u || lwm_read_u16(matmul_node + 4u) != 1u ||
        lwm_read_u16(add_node) != LW_OP_ADD || lwm_read_u16(add_node + 2u) != 2u ||
        lwm_read_u16(add_node + 4u) != 1u || lwm_read_u32(add_node + 40u) != logits_index) {
        return 0;
    }
    matmul_input_index = lwm_read_u32(matmul_node + 8u);
    weights_index = lwm_read_u32(matmul_node + 12u);
    matmul_output_index = lwm_read_u32(matmul_node + 40u);
    if (lwm_read_u32(add_node + 8u) == matmul_output_index) {
        bias_index = lwm_read_u32(add_node + 12u);
    } else if (lwm_read_u32(add_node + 12u) == matmul_output_index) {
        bias_index = lwm_read_u32(add_node + 8u);
    } else {
        return 0;
    }
    activation = &session->tensors[matmul_input_index];
    weights = &session->tensors[weights_index];
    matmul_output = &session->tensors[matmul_output_index];
    bias = &session->tensors[bias_index];
    prepared = prepared_constant_for_node(session, matmul_node_index, profile);
    if (prepared == NULL || prepared->kind != LW_PREPARED_CONSTANT_MATMUL_PACKED16 ||
        activation->dtype != LW_DTYPE_F32 || activation->rank != 3u ||
        activation->dimensions[0] != 1 || activation->dimensions[1] != (int32_t)time_steps ||
        activation->dimensions[2] <= 0 || weights->dtype != LW_DTYPE_F32 ||
        weights->rank != 2u || weights->dimensions[0] != activation->dimensions[2] ||
        weights->dimensions[1] != (int32_t)class_count ||
        (weights->flags & LWM_V0_TENSOR_FLAG_CONSTANT) == 0u ||
        matmul_output->dtype != LW_DTYPE_F32 || matmul_output->rank != 3u ||
        matmul_output->dimensions[0] != 1 ||
        matmul_output->dimensions[1] != (int32_t)time_steps ||
        matmul_output->dimensions[2] != (int32_t)class_count || bias->dtype != LW_DTYPE_F32 ||
        bias->rank != 1u || bias->dimensions[0] != (int32_t)class_count ||
        (bias->flags & LWM_V0_TENSOR_FLAG_CONSTANT) == 0u) {
        return 0;
    }
    graph_input_index = lwm_read_u32(model->bytes + (size_t)model->input_offset);
    projection->matmul_node_index = matmul_node_index;
    projection->add_node_index = add_node_index;
    projection->activation = tensor_input_data(session, matmul_input_index, graph_input_index,
                                               graph_input);
    projection->packed_weights =
        (const float*)(const void*)(session->packed_weights +
                                    (size_t)prepared->packed_weight_offset);
    projection->bias = tensor_input_data(session, bias_index, graph_input_index, graph_input);
    projection->logits = tensor_output_data(session, matmul_output_index);
    projection->rows = time_steps;
    projection->inner_dimension = (uint32_t)activation->dimensions[2];
    projection->columns = class_count;
    return projection->activation != NULL && projection->bias != NULL &&
           projection->logits != NULL;
}

static void profile_simple_node(lw_execution_profile* profile, const lw_session* session,
                                uint32_t node_index, uint64_t elapsed) {
    const uint8_t* node;
    uint32_t operation;
    if (profile == NULL || node_index >= session->model->info.node_count) {
        return;
    }
    if (elapsed == 0u) {
        elapsed = 1u;
    }
    node = session->model->bytes + (size_t)session->model->node_offset +
           (size_t)node_index * LWM_V0_NODE_SIZE;
    operation = (uint32_t)lwm_read_u16(node);
    if (operation < LW_EXECUTION_PROFILE_OPERATOR_CAPACITY &&
        profile->operator_nanoseconds[operation] <= UINT64_MAX - elapsed &&
        profile->operator_invocations[operation] != UINT64_MAX) {
        profile->operator_nanoseconds[operation] += elapsed;
        ++profile->operator_invocations[operation];
    }
    if (node_index < LW_EXECUTION_PROFILE_NODE_CAPACITY &&
        profile->node_nanoseconds[node_index] <= UINT64_MAX - elapsed &&
        profile->node_invocations[node_index] != UINT64_MAX) {
        profile->node_nanoseconds[node_index] += elapsed;
        ++profile->node_invocations[node_index];
    }
}

#if defined(LW_EXPERIMENTAL_CTC_TILED)
static lw_status execute_packed_ctc_projection_tiled(
    lw_session* session, const lw_packed_ctc_projection* projection, uint32_t* best_indices,
    float* best_probabilities, uint32_t time_steps, uint32_t class_count,
    uint64_t* projection_elapsed, uint64_t* softmax_elapsed, lw_execution_profile* profile,
    lw_error* error) {
    uint32_t offset = 0u;
    uint64_t projection_started = profile == NULL ? 0u : profile->clock(profile->clock_context);
    uint64_t softmax_total = 0u;
    uint64_t projection_total = 0u;
    while (offset < time_steps) {
        uint32_t rows = time_steps - offset;
        uint64_t activation_offset;
        uint64_t scratch_elements;
        uint64_t block_started = profile == NULL ? 0u : profile->clock(profile->clock_context);
        uint64_t block_finished;
        uint64_t block_elapsed = 0u;
        uint64_t softmax_started;
        uint64_t softmax_finished;
        uint64_t softmax_block_elapsed = 0u;
        lw_status status;
        if (rows > session->ctc_logits_scratch_rows) {
            rows = session->ctc_logits_scratch_rows;
        }
        if (rows == 0u || offset > UINT32_MAX - rows ||
            (uint64_t)offset * projection->inner_dimension > UINT64_MAX) {
            lw_set_error(error, LW_STATUS_OUT_OF_BOUNDS, "CTC tiled projection dimensions overflow");
            return LW_STATUS_OUT_OF_BOUNDS;
        }
        activation_offset = (uint64_t)offset * projection->inner_dimension;
        scratch_elements = (uint64_t)rows * class_count;
        if (scratch_elements > session->ctc_logits_scratch_elements ||
            activation_offset > (uint64_t)SIZE_MAX ||
            (uint64_t)(size_t)activation_offset != activation_offset) {
            lw_set_error(error, LW_STATUS_OUT_OF_BOUNDS, "CTC tiled projection buffer is too large");
            return LW_STATUS_OUT_OF_BOUNDS;
        }
        {
            uint32_t head_workers = 1u;
            lw_thread_pool* head_pool = lw_session_execution_pool(session, &head_workers);
            head_workers = lw_ctc_head_parallel_worker_count(head_pool, head_workers, rows,
                                                             projection->inner_dimension,
                                                             projection->columns);
            if (head_workers > 1u) {
                /* Row-parallel head projection: bit-identical per element. */
                lw_ctc_head_bias_argmax_parallel_f32(
                    head_pool, head_workers,
                    projection->activation + (size_t)activation_offset,
                    projection->packed_weights, projection->bias, session->ctc_logits_scratch,
                    best_indices + offset, rows, projection->inner_dimension,
                    projection->columns);
            } else {
                lw_avx2_packed_matmul_bias_argmax_f32(
                    projection->activation + (size_t)activation_offset, projection->packed_weights,
                    projection->bias, session->ctc_logits_scratch, best_indices + offset, 1u, rows,
                    projection->inner_dimension, projection->columns);
            }
        }
        block_finished = profile == NULL ? 0u : profile->clock(profile->clock_context);
        if (profile != NULL && block_finished >= block_started) {
            block_elapsed = block_finished - block_started;
        }
        projection_total += block_elapsed;
        softmax_started = profile == NULL ? 0u : profile->clock(profile->clock_context);
        status = lw_ctc_emitted_softmax_contiguous_f32(
            session->ctc_logits_scratch, best_indices + offset,
            best_probabilities + offset, rows, class_count);
        softmax_finished = profile == NULL ? 0u : profile->clock(profile->clock_context);
        if (profile != NULL && softmax_finished >= softmax_started) {
            softmax_block_elapsed = softmax_finished - softmax_started;
        }
        softmax_total += softmax_block_elapsed;
        if (status != LW_STATUS_OK) {
            lw_set_error(error, status, "tiled CTC logits contain invalid values");
            return status;
        }
        if (offset != 0u && best_indices[offset] != 0u &&
            best_indices[offset] == best_indices[offset - 1u]) {
            best_probabilities[offset] = 0.0f;
        }
        offset += rows;
    }
    if (profile != NULL) {
        uint64_t projection_finished = profile->clock(profile->clock_context);
        if (projection_finished >= projection_started && projection_total == 0u) {
            uint64_t total_elapsed = projection_finished - projection_started;
            if (total_elapsed >= softmax_total) {
                projection_total = total_elapsed - softmax_total;
            }
        }
    }
    if (projection_elapsed != NULL) {
        *projection_elapsed = projection_total;
    }
    if (softmax_elapsed != NULL) {
        *softmax_elapsed = softmax_total;
    }
    return LW_STATUS_OK;
}
#endif

lw_status lw_execute_session_f32_ctc_greedy(
    lw_session* session, const float* input, uint64_t input_element_count,
    uint32_t* best_indices, float* best_probabilities, uint32_t time_steps,
    uint32_t class_count, lw_execution_profile* profile, lw_error* error) {
    return lw_execute_session_f32_ctc_greedy_filtered(session, input, input_element_count, best_indices,
        best_probabilities, time_steps, class_count, NULL, profile, error);
}

lw_status lw_execute_session_f32_ctc_greedy_filtered(
    lw_session* session, const float* input, uint64_t input_element_count,
    uint32_t* best_indices, float* best_probabilities, uint32_t time_steps,
    uint32_t class_count, const uint8_t* mask, lw_execution_profile* profile, lw_error* error) {
    uint32_t logits_index;
    uint32_t softmax_node_index;
    lw_packed_ctc_projection projection = {0};
    const float* logits;
    int fused_projection;
    int neon_projection;
    int tiled_projection = 0;
    int softmax_done = 0;
    uint64_t started = 0u;
    uint64_t elapsed = 0u;
    lw_status status;
    if (session == NULL || input == NULL || best_indices == NULL || best_probabilities == NULL) {
        lw_set_error(error, LW_STATUS_INVALID_ARGUMENT,
                     "session, input, and CTC greedy outputs are required");
        return LW_STATUS_INVALID_ARGUMENT;
    }
    if (profile != NULL &&
        (profile->struct_size != sizeof(*profile) || profile->reserved != 0u ||
         profile->clock == NULL)) {
        lw_set_error(error, LW_STATUS_INVALID_ARGUMENT,
                     "an initialized execution profile and clock are required");
        return LW_STATUS_INVALID_ARGUMENT;
    }
    if (!ctc_greedy_tail(session, time_steps, class_count, &logits_index)) {
        lw_set_error(error, LW_STATUS_UNSUPPORTED,
                     "session output is not a supported terminal CTC Softmax");
        return LW_STATUS_UNSUPPORTED;
    }
    softmax_node_index = session->model->info.node_count - 1u;
    fused_projection = mask == NULL && match_packed_ctc_projection(session, input, logits_index, time_steps,
                                                                   class_count, profile, &projection);
    neon_projection = fused_projection && lw_simd_level_is_neon(session->cpu.simd);
    if (profile != NULL) {
        if (profile->ctc_greedy_invocations != UINT64_MAX) {
            ++profile->ctc_greedy_invocations;
        }
        if (fused_projection) {
            if (profile->ctc_packed_projection_invocations != UINT64_MAX) {
                ++profile->ctc_packed_projection_invocations;
            }
            if (profile->packed_matmul_invocations != UINT64_MAX) {
                ++profile->packed_matmul_invocations;
            }
        } else if (profile->ctc_generic_projection_invocations != UINT64_MAX) {
            ++profile->ctc_generic_projection_invocations;
        }
    }
    status = execute_session_nodes_f32(
        session, input, input_element_count,
        fused_projection ? projection.matmul_node_index : softmax_node_index, profile, error);
    if (status != LW_STATUS_OK) {
        return status;
    }
    if (fused_projection) {
        uint64_t projection_started = profile == NULL ? 0u : profile->clock(profile->clock_context);
        uint64_t projection_elapsed = 0u;
        if (neon_projection) {
            /* Bias is applied as the packed GEMM stores each tile. The
             * greedy decoder consumes logits directly from that same buffer. */
            uint32_t head_workers;
            lw_thread_pool* head_pool = lw_session_execution_pool(session, &head_workers);
            head_workers = lw_ctc_head_parallel_worker_count(head_pool, head_workers,
                                                             projection.rows,
                                                             projection.inner_dimension,
                                                             projection.columns);
            lw_thread_pool_run(head_pool, head_workers, execute_neon_projection_slice, &projection);
        } else
#if defined(LW_EXPERIMENTAL_CTC_TILED)
        if (session->ctc_logits_scratch != NULL && session->ctc_logits_scratch_rows != 0u) {
            uint64_t tiled_softmax_elapsed = 0u;
            status = execute_packed_ctc_projection_tiled(
                session, &projection, best_indices, best_probabilities, time_steps, class_count,
                &projection_elapsed, &tiled_softmax_elapsed, profile, error);
            if (status != LW_STATUS_OK) {
                return status;
            }
            tiled_projection = 1;
            softmax_done = 1;
            if (profile != NULL) {
                profile_simple_node(profile, session, projection.matmul_node_index,
                                    projection_elapsed);
                profile_simple_node(profile, session, projection.add_node_index, 1u);
                profile_simple_node(profile, session, softmax_node_index,
                                    tiled_softmax_elapsed);
            }
        } else
#endif
        {
            uint32_t head_workers = 1u;
            lw_thread_pool* head_pool = lw_session_execution_pool(session, &head_workers);
            head_workers = lw_ctc_head_parallel_worker_count(head_pool, head_workers,
                                                             projection.rows,
                                                             projection.inner_dimension,
                                                             projection.columns);
            if (head_workers > 1u) {
                /* Row-parallel head projection: bit-identical per element. */
                lw_ctc_head_bias_argmax_parallel_f32(
                    head_pool, head_workers, projection.activation, projection.packed_weights,
                    projection.bias, projection.logits, best_indices, projection.rows,
                    projection.inner_dimension, projection.columns);
            } else {
                lw_avx2_packed_matmul_bias_argmax_f32(
                    projection.activation, projection.packed_weights, projection.bias,
                    projection.logits, best_indices, 1u, projection.rows,
                    projection.inner_dimension, projection.columns);
            }
        }
        if (profile != NULL) {
            if (!tiled_projection) {
                uint64_t projection_finished = profile->clock(profile->clock_context);
                if (projection_finished >= projection_started) {
                    projection_elapsed = projection_finished - projection_started;
                }
                profile_simple_node(profile, session, projection.matmul_node_index,
                                    projection_elapsed);
                profile_simple_node(profile, session, projection.add_node_index, 1u);
            }
        }
        logits = projection.logits;
    } else {
        logits = tensor_input_data(
            session, logits_index,
            lwm_read_u32(session->model->bytes + (size_t)session->model->input_offset), input);
    }
    if (!softmax_done && profile != NULL) {
        started = profile->clock(profile->clock_context);
    }
    if (!softmax_done) {
        if (mask != NULL)
            status = lw_ctc_greedy_softmax_masked_f32(logits, mask, best_indices, best_probabilities,
                                                      time_steps, class_count);
        else status = fused_projection && !neon_projection
                 ? lw_ctc_emitted_softmax_contiguous_f32(
                       logits, best_indices, best_probabilities, time_steps, class_count)
                 : lw_ctc_greedy_softmax_contiguous_f32(
                       logits, best_indices, best_probabilities, time_steps, class_count);
    }
    if (!softmax_done && profile != NULL) {
        uint64_t finished = profile->clock(profile->clock_context);
        if (finished >= started) {
            elapsed = finished - started;
        }
        if (elapsed == 0u) {
            elapsed = 1u;
        }
        if (profile->operator_nanoseconds[LW_OP_SOFTMAX] <= UINT64_MAX - elapsed &&
            profile->operator_invocations[LW_OP_SOFTMAX] != UINT64_MAX) {
            profile->operator_nanoseconds[LW_OP_SOFTMAX] += elapsed;
            ++profile->operator_invocations[LW_OP_SOFTMAX];
        }
        if (softmax_node_index < LW_EXECUTION_PROFILE_NODE_CAPACITY &&
            profile->node_nanoseconds[softmax_node_index] <= UINT64_MAX - elapsed &&
            profile->node_invocations[softmax_node_index] != UINT64_MAX) {
            profile->node_nanoseconds[softmax_node_index] += elapsed;
            ++profile->node_invocations[softmax_node_index];
        }
    }
    if (status != LW_STATUS_OK) {
        lw_set_error(error, status, "terminal CTC logits contain invalid values");
        return status;
    }
    lw_set_error(error, LW_STATUS_OK, "");
    return LW_STATUS_OK;
}

lw_status lw_execute_graph(lw_session* session, const float* const* inputs,
                           const uint64_t* input_elements, uint32_t input_count,
                           void* const* outputs, const uint64_t* output_bytes,
                           uint32_t output_count, lw_error* error) {
    const lw_model* model;
    uint32_t i, first_index;
    lw_status status;
    if (session == NULL || inputs == NULL || input_elements == NULL ||
        outputs == NULL || output_bytes == NULL || session->bound_graph_inputs != NULL) {
        lw_set_error(error, LW_STATUS_INVALID_ARGUMENT, "invalid graph input or output buffers");
        return LW_STATUS_INVALID_ARGUMENT;
    }
    model = session->model;
    if (input_count == 0u || input_count != model->info.input_count ||
        output_count != model->info.output_count) {
        lw_set_error(error, LW_STATUS_INVALID_ARGUMENT, "graph input or output count mismatch");
        return LW_STATUS_INVALID_ARGUMENT;
    }
    first_index = lwm_read_u32(model->bytes + (size_t)model->input_offset);
    for (i = 0u; i < input_count; ++i) {
        uint32_t index = lwm_read_u32(model->bytes + (size_t)model->input_offset + i * 4u);
        const lw_runtime_tensor* tensor = &session->tensors[index];
        if (inputs[i] == NULL || tensor->dtype != LW_DTYPE_F32 ||
            input_elements[i] != tensor_element_count(tensor)) {
            lw_set_error(error, LW_STATUS_INVALID_SHAPE, "graph input type or length mismatch");
            return LW_STATUS_INVALID_SHAPE;
        }
    }
    for (i = 0u; i < output_count; ++i) {
        uint32_t index = lwm_read_u32(model->bytes + (size_t)model->output_offset + i * 4u);
        if (outputs[i] == NULL || output_bytes[i] != session->tensors[index].byte_size) {
            lw_set_error(error, LW_STATUS_INVALID_SHAPE, "graph output length mismatch");
            return LW_STATUS_INVALID_SHAPE;
        }
    }
    session->bound_graph_inputs = inputs;
    status = execute_session_nodes_f32(session, inputs[0], input_elements[0],
                                       model->info.node_count, NULL, error);
    if (status == LW_STATUS_OK) {
        for (i = 0u; i < output_count; ++i) {
            uint32_t index = lwm_read_u32(model->bytes + (size_t)model->output_offset + i * 4u);
            const float* source = tensor_input_data(session, index, first_index, inputs[0]);
            if (source == NULL) {
                status = LW_STATUS_INVALID_SHAPE;
                lw_set_error(error, status, "graph output has no backing storage");
                break;
            }
            memcpy(outputs[i], source, (size_t)output_bytes[i]);
        }
    }
    session->bound_graph_inputs = NULL;
    return status;
}

lw_status lw_execute_session_f32(lw_session* session, const float* input,
                                 uint64_t input_element_count, float* output,
                                 uint64_t output_element_count, lw_error* error) {
    return execute_session_f32(session, input, input_element_count, output, output_element_count,
                               NULL, error);
}

lw_status lw_execute_session_f32_profiled(lw_session* session, const float* input,
                                          uint64_t input_element_count, float* output,
                                          uint64_t output_element_count,
                                          lw_execution_profile* profile, lw_error* error) {
    if (profile == NULL || profile->struct_size != sizeof(*profile) || profile->reserved != 0u ||
        profile->clock == NULL) {
        lw_set_error(error, LW_STATUS_INVALID_ARGUMENT,
                     "an initialized execution profile and clock are required");
        return LW_STATUS_INVALID_ARGUMENT;
    }
    return execute_session_f32(session, input, input_element_count, output, output_element_count,
                               profile, error);
}
