#include "lw_infer.h"
#include "model_internal.h"
#include "parallel_internal.h"
#include "rec_internal.h"

#include <stdio.h>

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static int expect_status(lw_status actual, lw_status expected) {
    return actual == expected;
}

typedef struct alignment_check {
    uint32_t count;
    uint32_t last_end;
    int invalid;
} alignment_check;

static void check_span(void* context, uint32_t line, const lw_ctc_span* span,
                       uint32_t steps, uint32_t resized, uint32_t tensor) {
    alignment_check* check = (alignment_check*)context;
    if (line != 0u || span->text_utf8 == NULL || span->text_bytes == 0u ||
        span->start_column < check->last_end || span->end_column <= span->start_column ||
        span->end_column > steps || !(span->score >= 0.0f && span->score <= 1.0f) ||
        resized == 0u || resized > tensor) check->invalid = 1;
    check->last_end = span->end_column;
    ++check->count;
}

static int check_character_boxes(void) {
    const lw_detection_box horizontal = {0, 0, 80, 0, 80, 10, 0, 10, 1.0f, 0u};
    const lw_detection_box vertical = {0, 0, 10, 0, 10, 80, 0, 80, 1.0f, 0u};
    const lw_ctc_span first = {"A", 1u, 0u, 2u, 1.0f};
    const lw_ctc_span second = {"B", 1u, 4u, 5u, 1.0f};
    lw_polygon_point box[4];
    if (lw_ctc_estimate_character_box(&horizontal, 0u, &first, NULL, &second, 8u, 8u, 8u,
                                      box) != LW_STATUS_OK ||
        box[0].x != 0.0f || box[1].x != 30.0f || box[2].y != 10.0f) return 0;
    if (lw_ctc_estimate_character_box(&horizontal, 180u, &first, NULL, &second, 8u, 8u, 8u,
                                      box) != LW_STATUS_OK ||
        box[0].x != 50.0f || box[1].x != 80.0f) return 0;
    return lw_ctc_estimate_character_box(&vertical, 0u, &first, NULL, &second, 8u, 8u, 8u,
                                          box) == LW_STATUS_OK &&
           box[0].y == 80.0f && box[1].y == 50.0f && box[2].x == 10.0f;
}

/* The first per-request filter on each line worker retains the same model
 * and dictionary. Separate retain and release phases so a lost increment
 * is visible before any worker can free the last reference. */
enum { RETAINS_PER_WORKER = 32768 };
typedef struct {
    lw_model* model;
    lw_rec_dictionary* dictionary;
    int release;
} shared_assets;

static void exercise_references(void* opaque, uint32_t worker, uint32_t workers) {
    shared_assets* assets = (shared_assets*)opaque;
    (void)worker;
    (void)workers;
    for (int i = 0; i < RETAINS_PER_WORKER; ++i) {
        if (assets->release) {
            lw_model_free(assets->model);
            lw_rec_dictionary_free(assets->dictionary);
        } else {
            lw_model_retain(assets->model);
            lw_rec_dictionary_retain(assets->dictionary);
        }
    }
}

static int check_shared_assets(const char* path, const char* keys) {
    shared_assets assets = {0};
    lw_error error;
    lw_thread_pool* pool;
    uint32_t workers, expected, classes;
    int ok = 0;
    lw_error_init(&error);
    if (lw_model_load(path, NULL, &assets.model, &error) != LW_STATUS_OK) return 0;
    if (lw_rec_dictionary_load(keys, &assets.dictionary, &error) != LW_STATUS_OK) {
        lw_model_free(assets.model);
        return 0;
    }
    classes = lw_rec_dictionary_class_count(assets.dictionary);
    pool = lw_thread_pool_create(4u);
    workers = lw_thread_pool_worker_count(pool);
    lw_thread_pool_run(pool, workers, exercise_references, &assets);
    expected = 1u + workers * RETAINS_PER_WORKER;
    if (lw_atomic_u32_load_acquire(&assets.model->ref_count) != expected) {
        fprintf(stderr, "shared REC model retained %u references, expected %u\n",
                (unsigned)lw_atomic_u32_load_acquire(&assets.model->ref_count), (unsigned)expected);
    } else {
        assets.release = 1;
        lw_thread_pool_run(pool, workers, exercise_references, &assets);
        ok = lw_atomic_u32_load_acquire(&assets.model->ref_count) == 1u &&
             lw_rec_dictionary_class_count(assets.dictionary) == classes;
    }
    lw_thread_pool_free(pool);
    lw_rec_dictionary_free(assets.dictionary);
    lw_model_free(assets.model);
    return ok;
}

int main(int argc, char** argv) {
    lw_recognizer* recognizer = NULL;
    lw_recognizer* limited = NULL;
    lw_recognizer* filtered = NULL;
    lw_recognizer_options options;
    lw_recognizer_info info;
    lw_recognition_result result;
    lw_error error;
    uint8_t source[5u * 24u];
    char* text = NULL;
    char* override_text = NULL;
    alignment_check check = {0};
    lw_recognition_run_options run_options = {sizeof(run_options), 1u, NULL, NULL, check_span, &check};
    uint64_t required;
    lw_status status;
    uint32_t index;
    int return_code = 1;
    if (argc != 3) {
        return 2;
    }
    if (!check_character_boxes() || !check_shared_assets(argv[1], argv[2])) return 1;
    for (index = 0u; index < sizeof(source); ++index) {
        source[index] = (uint8_t)((index * 37u + 11u) & 0xffu);
    }

    lw_recognizer_options_init(&options);
    options.reserved0 = 1u;
    lw_error_init(&error);
    status = lw_recognizer_create(argv[1], argv[2], &options, &recognizer, &error);
    if (!expect_status(status, LW_STATUS_INVALID_ARGUMENT) || recognizer != NULL) {
        goto cleanup;
    }

    lw_recognizer_options_init(&options);
    options.target_width = 80u;
    lw_error_init(&error);
    status = lw_recognizer_create(argv[1], argv[2], &options, &recognizer, &error);
    if (!expect_status(status, LW_STATUS_OK) || recognizer == NULL) {
        goto cleanup;
    }
    lw_recognizer_info_init(&info);
    if (!expect_status(lw_recognizer_get_info(recognizer, &info), LW_STATUS_OK) ||
        info.target_width != 80u || info.input_height != 48u || info.time_steps == 0u ||
        info.class_count != 6906u || info.max_text_capacity == 0u || info.workspace_size == 0u) {
        goto cleanup;
    }

    lw_recognition_result_init(&result);
    lw_error_init(&error);
    status = lw_recognizer_recognize_bgr_u8(recognizer, source, 5u * 24u - 4u, 7u, 5u, 24u, NULL,
                                            0u, &result, &error);
    if (!expect_status(status, LW_STATUS_INVALID_SHAPE)) {
        goto cleanup;
    }

    lw_recognition_result_init(&result);
    lw_error_init(&error);
    status = lw_recognizer_recognize_bgr_u8(recognizer, source, sizeof(source), 7u, 5u, 24u, NULL,
                                            0u, &result, &error);
    if (!expect_status(status, LW_STATUS_OK) || result.required_text_capacity == 0u ||
        result.time_steps != info.time_steps) {
        goto cleanup;
    }
    required = result.required_text_capacity;
    if (required > SIZE_MAX || (text = (char*)malloc((size_t)required)) == NULL) {
        goto cleanup;
    }
    lw_recognition_result_init(&result);
    lw_error_init(&error);
    status = lw_recognizer_recognize_bgr_u8(recognizer, source, sizeof(source), 7u, 5u, 24u, text,
                                            required - 1u, &result, &error);
    if (!expect_status(status, LW_STATUS_OUT_OF_BOUNDS) ||
        result.required_text_capacity != required) {
        goto cleanup;
    }
    lw_recognition_result_init(&result);
    lw_error_init(&error);
    status = lw_recognizer_recognize_bgr_u8(recognizer, source, sizeof(source), 7u, 5u, 24u, text,
                                            required, &result, &error);
    if (!expect_status(status, LW_STATUS_OK) || result.required_text_capacity != required ||
        text[required - 1u] != '\0') {
        goto cleanup;
    }

    status = lw_recognizer_create_with_character_filter(argv[1], argv[2], "", NULL,
                                                        &options, &filtered, &error);
    if (status != LW_STATUS_OK || filtered == NULL) goto cleanup;
    override_text = (char*)malloc((size_t)required);
    if (override_text == NULL) goto cleanup;
    lw_recognition_result_init(&result);
    status = lw_recognizer_recognize_bgr_u8_with_options(filtered, source, sizeof(source), 7u, 5u, 24u,
        override_text, required, &result, &run_options, &error);
    if (status != LW_STATUS_OK || result.required_text_capacity != required || strcmp(text, override_text) ||
        check.invalid || check.count != result.emitted_count) goto cleanup;
    status = lw_recognizer_recognize_bgr_u8(filtered, source, sizeof(source), 7u, 5u, 24u,
        override_text, required, &result, &error);
    if (status != LW_STATUS_OK || result.required_text_capacity != 1u ||
        result.emitted_count != 0u || override_text[0] != '\0') goto cleanup;
    memset(&result, 0, sizeof(result));
    lw_error_init(&error);
    status = lw_recognizer_recognize_bgr_u8(recognizer, source, sizeof(source), 7u, 5u, 24u, text,
                                            required, &result, &error);
    if (!expect_status(status, LW_STATUS_INVALID_ARGUMENT)) {
        goto cleanup;
    }

    lw_recognizer_options_init(&options);
    options.target_width = 80u;
    options.max_image_pixels = 34u;
    lw_error_init(&error);
    status = lw_recognizer_create(argv[1], argv[2], &options, &limited, &error);
    if (!expect_status(status, LW_STATUS_OK) || limited == NULL) {
        goto cleanup;
    }
    lw_recognition_result_init(&result);
    lw_error_init(&error);
    status = lw_recognizer_recognize_bgr_u8(limited, source, sizeof(source), 7u, 5u, 24u, NULL, 0u,
                                            &result, &error);
    if (!expect_status(status, LW_STATUS_MEMORY_LIMIT)) {
        goto cleanup;
    }
    return_code = 0;

cleanup:
    free(override_text);
    lw_recognizer_free(filtered);
    free(text);
    lw_recognizer_free(limited);
    lw_recognizer_free(recognizer);
    return return_code;
}
