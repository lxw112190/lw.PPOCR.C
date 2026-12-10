#ifndef LW_REC_INTERNAL_H
#define LW_REC_INTERNAL_H

/* Private REC preprocessing, dictionary and CTC-decoding contracts. */

#include "lw_infer.h"

#include <stddef.h>
#include <stdint.h>

#define LW_REC_INPUT_HEIGHT 48u

typedef struct lw_rec_dictionary lw_rec_dictionary;
typedef struct lw_model lw_model;

/* Full OCR may treat the public REC target width as a maximum and select a
 * smaller graph width for short crops. These helpers stay private so the
 * stable C ABI and recognition-only behavior remain unchanged. */
lw_status lw_recognizer_enable_adaptive_width(lw_recognizer* recognizer, uint32_t enabled,
                                              lw_error* error);
lw_status lw_recognizer_enable_resident_widths(lw_recognizer* recognizer, lw_error* error);
uint32_t lw_recognizer_target_width_for_image(const lw_recognizer* recognizer,
                                              uint32_t source_width, uint32_t source_height);
uint32_t lw_recognizer_current_target_width(const lw_recognizer* recognizer);

lw_status lw_rec_preprocess_bgr_u8_nhwc(const uint8_t* source, uint64_t source_byte_count,
                                        uint32_t source_width, uint32_t source_height,
                                        uint32_t source_stride, uint32_t target_width, float* output,
                                        uint64_t output_element_count, uint32_t* resized_width);

lw_status lw_rec_preprocess_bgr_u8(const uint8_t* source, uint64_t source_byte_count,
                                   uint32_t source_width, uint32_t source_height,
                                   uint32_t source_stride, uint32_t target_width, float* output,
                                   uint64_t output_element_count, uint32_t* resized_width);

lw_status lw_rec_dictionary_load(const char* path_utf8, lw_rec_dictionary** out_dictionary,
                                 lw_error* error);
void lw_rec_dictionary_free(lw_rec_dictionary* dictionary);
void lw_rec_dictionary_retain(lw_rec_dictionary* dictionary);
lw_status lw_rec_dictionary_order_text(const lw_rec_dictionary* dictionary, char* text,
                                      size_t bytes, lw_error* error);
uint32_t lw_rec_dictionary_class_count(const lw_rec_dictionary* dictionary);
lw_status lw_recognizer_prepare_run_filter(const lw_recognizer* recognizer,
                                           const lw_recognition_run_options* options,
                                           uint8_t** mask, lw_error* error);
lw_status lw_recognizer_recognize_with_mask(
    lw_recognizer* recognizer, const uint8_t* source, uint64_t source_byte_count,
    uint32_t source_width, uint32_t source_height, uint32_t source_stride,
    char* text_utf8, uint64_t text_capacity, lw_recognition_result* result, int replace_filter,
    const uint8_t* mask, lw_ctc_span_callback callback, void* context, lw_error* error);
void lw_rec_ctc_emit_alignment(const lw_rec_dictionary* dictionary, const uint32_t* indices,
                               const float* scores, const float* probabilities, uint32_t steps,
                               uint32_t classes, uint32_t resized_width, uint32_t tensor_width,
                               lw_ctc_span_callback callback, void* context);
uint32_t lw_rec_dictionary_max_label_byte_count(const lw_rec_dictionary* dictionary);

lw_status lw_rec_dictionary_filter(const lw_rec_dictionary* dictionary,
                                   const char* allowed, const char* blocked,
                                   uint8_t** out_mask, lw_error* error);
lw_status lw_rec_filter_probabilities(float* probabilities, uint32_t steps,
                                      uint32_t classes, const uint8_t* mask);

lw_status lw_rec_ctc_decode_f32(const lw_rec_dictionary* dictionary, const float* probabilities,
                                uint64_t probability_element_count, uint32_t time_steps,
                                uint32_t class_count, char* text_utf8, uint64_t text_capacity,
                                uint64_t* required_capacity, float* score, uint32_t* emitted_count,
                                lw_error* error);
lw_status lw_rec_ctc_decode_known_capacity_f32(const lw_rec_dictionary* dictionary,
                                               const float* probabilities,
                                               uint64_t probability_element_count,
                                               uint32_t time_steps, uint32_t class_count,
                                               char* text_utf8, uint64_t text_capacity,
                                               uint64_t* required_capacity, float* score,
                                               uint32_t* emitted_count, lw_error* error);
lw_status lw_rec_ctc_decode_greedy_f32(const lw_rec_dictionary* dictionary,
                                       const uint32_t* best_indices,
                                       const float* best_probabilities, uint32_t time_steps,
                                       uint32_t class_count, char* text_utf8,
                                       uint64_t text_capacity, uint64_t* required_capacity,
                                       float* score, uint32_t* emitted_count, lw_error* error);
lw_status lw_rec_ctc_decode_greedy_known_capacity_f32(
    const lw_rec_dictionary* dictionary, const uint32_t* best_indices,
    const float* best_probabilities, uint32_t time_steps, uint32_t class_count,
    char* text_utf8, uint64_t text_capacity, uint64_t* required_capacity, float* score,
    uint32_t* emitted_count, lw_error* error);

lw_status lw_recognizer_clone(const lw_recognizer* source, lw_recognizer** out_recognizer,
                              lw_error* error);

/* Enable intra-op parallelism for the recognizer's CTC head projection.
 * thread_count <= 1 keeps the serial path. */
void lw_recognizer_set_intra_op_thread_count(lw_recognizer* recognizer, uint32_t thread_count);

#if defined(LW_EXPERIMENTAL_AVX2_FAST_PATH)
/* Test-only internal hook: disable the compiled x64 REC backend so the same
 * binary can measure canonical recognizer timing. */
void lw_recognizer_test_disable_x64_backend(lw_recognizer* recognizer);
/* Private lazy-fallback contract probe; not part of the public C ABI. */
int lw_recognizer_test_has_canonical_session(const lw_recognizer* recognizer);
uint32_t lw_recognizer_test_compiled_width_count(const lw_recognizer* recognizer);
#endif

#endif
