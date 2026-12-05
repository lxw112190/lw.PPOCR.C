#ifndef LW_SLANET_DECODER_H
#define LW_SLANET_DECODER_H
#include <stddef.h>
#include <stdint.h>

typedef struct lw_slanet_weights {
    const float *feature_weight, *query_weight, *query_bias, *energy_weight;
    const float *input_weight, *input_bias, *state_weight, *state_bias;
    const float *token_hidden_weight, *token_hidden_bias, *token_weight, *token_bias;
    const float *box_hidden_weight, *box_hidden_bias, *box_weight, *box_bias;
} lw_slanet_weights;

/* Internal SLANet_plus decoder for the pinned graph. The caller supplies
 * count > 0, a count x 96 feature matrix and a count x 256 projection buffer. */
void lw_slanet_project_features(const lw_slanet_weights* weights, const float* features,
                                uint32_t count, float* projected);
/* token < 50, state has 256 elements, attention has count elements,
 * probabilities has 50 elements and box has eight elements. */
void lw_slanet_decode_step(const lw_slanet_weights* weights, const float* features,
                            const float* projected, uint32_t count, uint32_t token,
                            float* state, float* attention, float* probabilities, float* box);
/* Decode from SOS through EOS (inclusive), bounded by capacity and the
 * model's 501-step limit. Outputs have capacity rows of 50 and 8 floats. */
uint32_t lw_slanet_decode(const lw_slanet_weights* weights, const float* features,
                          uint32_t count, float* projected, float* attention,
                          float* probabilities, float* boxes, uint32_t capacity);
#endif
