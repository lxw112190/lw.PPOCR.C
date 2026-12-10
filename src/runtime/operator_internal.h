#ifndef LW_OPERATOR_INTERNAL_H
#define LW_OPERATOR_INTERNAL_H

/*
 * LWM operator identifiers are an internal runtime contract. Keep the
 * numeric values in one place so execution, planning, and analysis cannot
 * silently drift apart. This header is private and is not part of the C ABI.
 */
enum {
    LW_OP_CONV = 1,
    LW_OP_ADD = 2,
    LW_OP_MUL = 3,
    LW_OP_DIV = 4,
    LW_OP_ERF = 5,
    LW_OP_HARD_SIGMOID = 6,
    LW_OP_BATCH_NORMALIZATION = 7,
    LW_OP_REDUCE_MEAN = 8,
    LW_OP_RELU = 9,
    LW_OP_AVERAGE_POOL = 10,
    LW_OP_SQUEEZE = 11,
    LW_OP_TRANSPOSE = 12,
    LW_OP_UNSQUEEZE = 13,
    LW_OP_MATMUL = 14,
    LW_OP_SOFTMAX = 15,
    LW_OP_RESHAPE = 16,
    LW_OP_CONCAT = 17,
    LW_OP_CONV_TRANSPOSE = 18,
    LW_OP_MAX_POOL = 19,
    LW_OP_RESIZE = 20,
    LW_OP_SIGMOID = 21,
    LW_OP_SUB = 22,
    LW_OP_SQRT = 23,
    LW_OP_POW = 24,
    LW_OP_SLICE = 25,
    LW_OP_GRID_SAMPLE = 26,
    LW_OP_RESIZE_ALIGN_CORNERS = 27,
    LW_OP_PAD_REFLECT = 28,
    LW_OP_PRELU = 29,
    LW_OP_HARD_SWISH = 30,
    LW_OP_TOPK = 31,
    LW_OP_LAYER_NORMALIZATION = 32,
    LW_OP_EXPAND = 33,
    LW_OP_CAST = 34,
    LW_OP_WHERE = 35,
    LW_OP_REDUCE_MAX = 36,
    LW_OP_REDUCE_MIN = 37,
    LW_OP_REDUCE_SUM = 38,
    LW_OP_RANGE = 39,
    LW_OP_TILE = 40,
    LW_OP_GATHER_ND = 41,
    LW_OP_GREATER = 42,
    LW_OP_FLOOR = 43,
    LW_OP_LOG = 44,
    LW_OP_CLIP = 45,
    LW_OP_SHAPE_TO_FLOAT = 46,
    LW_OP_BATCH_ROW_DOT = 47,
    LW_OP_INT64_MOD = 49,
    LW_OP_SCATTER_ND = 50,
    LW_OP_ARGMAX = 51,
    LW_OP_ABS = 52,
    LW_OP_NEG = 53,
    LW_OP_LESS = 54,
    LW_OP_F32_MOD = 55
};

#endif
