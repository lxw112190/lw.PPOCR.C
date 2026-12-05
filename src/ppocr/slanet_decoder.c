#include "slanet_decoder.h"
#include <math.h>
#include <string.h>

enum { FEATURES = 96, HIDDEN = 256, TOKENS = 50, GATES = 768 };

static void project(const float* input, uint32_t rows, const float* weights,
                    const float* bias, uint32_t columns, float* output) {
    uint32_t i, j;
    if (bias != NULL) memcpy(output, bias, columns * sizeof(float));
    else memset(output, 0, columns * sizeof(float));
    for (i = 0u; i < rows; ++i)
        for (j = 0u; j < columns; ++j)
            output[j] += input[i] * weights[(size_t)i * columns + j];
}

static float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

static void softmax(float* values, uint32_t count) {
    uint32_t i;
    float max = values[0], total = 0.0f;
    for (i = 1u; i < count; ++i)
        if (values[i] > max) max = values[i];
    for (i = 0u; i < count; ++i) {
        values[i] = expf(values[i] - max);
        total += values[i];
    }
    for (i = 0u; i < count; ++i) values[i] /= total;
}

void lw_slanet_project_features(const lw_slanet_weights* w, const float* features,
                                uint32_t count, float* projected) {
    uint32_t i;
    for (i = 0u; i < count; ++i)
        project(features + (size_t)i * FEATURES, FEATURES, w->feature_weight, NULL,
                HIDDEN, projected + (size_t)i * HIDDEN);
}

void lw_slanet_decode_step(const lw_slanet_weights* w, const float* features,
                            const float* projected, uint32_t count, uint32_t token,
                            float* state, float* attention, float* probabilities, float* box) {
    float query[HIDDEN], context[FEATURES] = {0}, input_gates[GATES], state_gates[GATES];
    float head[HIDDEN];
    uint32_t i, j;
    project(state, HIDDEN, w->query_weight, w->query_bias, HIDDEN, query);
    for (i = 0u; i < count; ++i) {
        float energy = 0.0f;
        for (j = 0u; j < HIDDEN; ++j)
            energy += tanhf(projected[(size_t)i * HIDDEN + j] + query[j]) * w->energy_weight[j];
        attention[i] = energy;
    }
    softmax(attention, count);
    for (i = 0u; i < count; ++i)
        for (j = 0u; j < FEATURES; ++j)
            context[j] += attention[i] * features[(size_t)i * FEATURES + j];

    project(context, FEATURES, w->input_weight, NULL, GATES, input_gates);
    for (j = 0u; j < GATES; ++j)
        input_gates[j] += w->input_weight[(size_t)(FEATURES + token) * GATES + j] + w->input_bias[j];
    project(state, HIDDEN, w->state_weight, w->state_bias, GATES, state_gates);
    for (i = 0u; i < HIDDEN; ++i) {
        float reset = sigmoid(input_gates[i] + state_gates[i]);
        float update = sigmoid(input_gates[HIDDEN + i] + state_gates[HIDDEN + i]);
        float candidate = tanhf(input_gates[2u * HIDDEN + i] + reset * state_gates[2u * HIDDEN + i]);
        state[i] = update * (state[i] - candidate) + candidate;
    }

    project(state, HIDDEN, w->token_hidden_weight, w->token_hidden_bias, HIDDEN, head);
    project(head, HIDDEN, w->token_weight, w->token_bias, TOKENS, probabilities);
    softmax(probabilities, TOKENS);
    project(state, HIDDEN, w->box_hidden_weight, w->box_hidden_bias, HIDDEN, head);
    project(head, HIDDEN, w->box_weight, w->box_bias, 8u, box);
    for (i = 0u; i < 8u; ++i) box[i] = sigmoid(box[i]);
}

uint32_t lw_slanet_decode(const lw_slanet_weights* weights, const float* features,
                          uint32_t count, float* projected, float* attention,
                          float* probabilities, float* boxes, uint32_t capacity) {
    float state[HIDDEN] = {0};
    uint32_t token = 0u;
    uint32_t step;
    if (count == 0u || capacity == 0u) return 0u;
    if (capacity > 501u) capacity = 501u;
    lw_slanet_project_features(weights, features, count, projected);
    for (step = 0u; step < capacity; ++step) {
        float* row = probabilities + (size_t)step * TOKENS;
        uint32_t i;
        lw_slanet_decode_step(weights, features, projected, count, token, state,
                              attention, row, boxes + (size_t)step * 8u);
        token = 0u;
        for (i = 1u; i < TOKENS; ++i)
            if (row[i] > row[token]) token = i;
        if (token == TOKENS - 1u) return step + 1u;
    }
    return step;
}
