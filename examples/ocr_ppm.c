#include "character_filter_args.h"
#include "lw_infer.h"

/* Full DET/CLS/REC example using only the public C ABI and a tiny PPM loader. */
#include "ppm_image.h"

#include <stdint.h>
#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#  include <shellapi.h>
#endif

/* Capacities cross the public ABI as fixed-width integers. Check them through
 * uint64_t so the same source remains warning-clean on 32-bit and 64-bit. */
#define LW_OCR_DEMO_DEFAULT_REC_MAX_WIDTH 960u

static int valid_rec_max_width(uint32_t value) {
    return value == 192u || value == 320u || value == 480u || value == 640u || value == 960u;
}

static int parse_rec_max_width(const char* text, uint32_t* value) {
    char* end = NULL;
    unsigned long parsed;
    if (text == NULL || value == NULL || *text == '\0')
        return 0;
    errno = 0;
    parsed = strtoul(text, &end, 10);
    if (errno == ERANGE || end == text || *end != '\0' || parsed > UINT32_MAX ||
        !valid_rec_max_width((uint32_t)parsed))
        return 0;
    *value = (uint32_t)parsed;
    return 1;
}

static int allocation_fits(uint64_t count, size_t element_size) {
    return element_size != 0u && count <= (uint64_t)(SIZE_MAX / element_size);
}

/* Map upright pixel-center coordinates back to the source page. */
static void source_point(uint32_t degrees, uint32_t width, uint32_t height,
                         float* x, float* y) {
    const float u = *x;
    const float v = *y;
    switch (degrees) {
    case 90u: *x = (float)(width - 1u) - v; *y = u; break;
    case 180u: *x = (float)(width - 1u) - u; *y = (float)(height - 1u) - v; break;
    case 270u: *x = v; *y = (float)(height - 1u) - u; break;
    default: break;
    }
}

static int correct_page(lw_example_ppm_image* image, uint32_t degrees) {
    const uint32_t width = image->width;
    const uint32_t height = image->height;
    const int swap = degrees == 90u || degrees == 270u;
    const uint32_t upright_width = swap ? height : width;
    const uint32_t upright_height = swap ? width : height;
    uint8_t* pixels;
    if (degrees == 0u) return 1;
    if (upright_width > UINT32_MAX / 3u) return 0;
    pixels = (uint8_t*)malloc((size_t)image->byte_count);
    if (pixels == NULL) return 0;
    for (uint32_t y = 0u; y < upright_height; ++y) {
        for (uint32_t x = 0u; x < upright_width; ++x) {
            uint32_t sx, sy;
            if (degrees == 90u) { sx = width - 1u - y; sy = x; }
            else if (degrees == 180u) { sx = width - 1u - x; sy = height - 1u - y; }
            else { sx = y; sy = height - 1u - x; }
            memcpy(pixels + ((size_t)y * upright_width + x) * 3u,
                   image->pixels + ((size_t)sy * width + sx) * 3u, 3u);
        }
    }
    free(image->pixels);
    image->pixels = pixels;
    image->width = upright_width;
    image->height = upright_height;
    return 1;
}

static int print_table(const char* encoder, const char* decoder, const lw_example_ppm_image* image,
                       const lw_ocr_line* lines, uint32_t count, const char* text, uint64_t bytes) {
    enum { STEPS = 501, DECODER_LIMIT = 4 * 1024 * 1024 };
    FILE* file = NULL;
    uint8_t* weights = NULL;
    lw_table_structure* table = NULL;
    float* predictions = NULL;
    uint32_t* assignments = NULL;
    char* html = NULL;
    uint32_t steps, required;
    lw_error error;
    int ok = 0;
    long size;
    lw_status status;
    lw_error_init(&error);
    if (decoder == NULL) {
        status = lw_table_structure_create_onnx(encoder, 488u, 488u, &table, &error);
    } else {
        file = lw_example_open_read_utf8(decoder);
        if (file == NULL || fseek(file, 0, SEEK_END) != 0 ||
            (size = ftell(file)) <= 0 || size > DECODER_LIMIT || fseek(file, 0, SEEK_SET) != 0)
            goto done;
        weights = (uint8_t*)malloc((size_t)size);
        if (weights == NULL || fread(weights, 1u, (size_t)size, file) != (size_t)size)
            goto done;
        status = lw_table_structure_create(encoder, weights, (uint64_t)size, 488u, 488u, &table, &error);
    }
    predictions = (float*)malloc(STEPS * 58u * sizeof(float));
    assignments = (uint32_t*)calloc(count == 0u ? 1u : count, sizeof(*assignments));
    if (status != LW_STATUS_OK || predictions == NULL || assignments == NULL ||
        lw_table_structure_run_bgr_u8(table, image->pixels, image->byte_count, image->width,
            image->height, image->width * 3u, predictions, predictions + STEPS * 50u,
            STEPS, &steps, &error) != LW_STATUS_OK ||
        lw_table_structure_match_lines(predictions, predictions + STEPS * 50u, steps,
            lines, count, assignments) != LW_STATUS_OK ||
        lw_table_structure_format_html_with_text(predictions, steps, lines, assignments,
            count, text, bytes, NULL, 0u, &required) != LW_STATUS_OK)
        goto done;
    html = (char*)malloc(required);
    if (html == NULL || lw_table_structure_format_html_with_text(predictions, steps, lines,
        assignments, count, text, bytes, html, required, &required) != LW_STATUS_OK)
        goto done;
    printf("table_html=%s\n", html);
    ok = 1;
done:
    if (!ok) fprintf(stderr, "table recognition failed: %s\n",
                     error.message[0] ? error.message : "unable to read model or format results");
    if (file != NULL) fclose(file);
    free(html);
    free(assignments);
    free(predictions);
    free(weights);
    lw_table_structure_free(table);
    return ok;
}

static int demo_main(int argc, char** argv) {
    const char* allowed = NULL;
    const char* blocked = NULL;
    lw_ocr* ocr = NULL;
    lw_document_orientation* orientation = NULL;
    lw_document_unwarper* unwarper = NULL;
    const char* unwarp_path = NULL;
    const char* table_encoder = NULL;
    const char* table_decoder = NULL;
    lw_ocr_info info;
    lw_ocr_result result;
    lw_ocr_line* lines = NULL;
    char* text = NULL;
    lw_error error;
    lw_example_ppm_image image;
    lw_status status;
    lw_ocr_options options;
    uint32_t rec_max_width = LW_OCR_DEMO_DEFAULT_REC_MAX_WIDTH;
    uint32_t index;
    uint32_t degrees = 0u, source_width, source_height;
    float orientation_score = 0.0f;
    int return_code = 1;
    memset(&image, 0, sizeof(image));
    if (!lw_example_parse_character_filter(&argc, argv, 6,
                                           &allowed, &blocked)) {
        fprintf(stderr, "duplicate character filter option\n");
        return 2;
    }
    if (argc >= 8 && strcmp(argv[argc - 2], "--table-onnx") == 0) {
        table_encoder = argv[argc - 1];
        argc -= 2;
    } else if (argc >= 9 && strcmp(argv[argc - 3], "--table") == 0) {
        table_encoder = argv[argc - 2];
        table_decoder = argv[argc - 1];
        argc -= 3;
    }
    if (argc >= 8 && strcmp(argv[argc - 2], "--unwarp") == 0) {
        unwarp_path = argv[argc - 1];
        argc -= 2;
    }
    if (argc < 6 || argc > 8) {
        fprintf(stderr, "usage: lw-ocr-ppm <det.lwm> <cls.lwm> <rec.lwm> "
                        "<dictionary.txt> <image.ppm> [rec-max-width [document-orientation.onnx]]\n"
                        "           [--unwarp UVDoc.onnx] [--table-onnx SLANet_plus.onnx | --table encoder.onnx decoder.bin]\n"
                        "           [--allow-chars UTF8] [--block-chars UTF8]\n"
                        "rec-max-width: 192, 320, 480, 640, or 960 (default: 960)\n");
        return 2;
    }
    if (argc >= 7 && !parse_rec_max_width(argv[6], &rec_max_width)) {
        fprintf(stderr, "invalid rec-max-width: %s\n", argv[6]);
        return 2;
    }
    if (!lw_example_ppm_image_load_bgr(argv[5], &image) || image.width > UINT32_MAX / 3u) {
        fprintf(stderr, "invalid P6 PPM image: %s\n", argv[5]);
        goto cleanup;
    }
    lw_error_init(&error);
    source_width = image.width;
    source_height = image.height;
    if (argc == 8) {
        status = lw_document_orientation_create(argv[7], &orientation, &error);
        if (status == LW_STATUS_OK)
            status = lw_document_orientation_classify_bgr_u8(
                orientation, image.pixels, image.byte_count, image.width, image.height,
                image.width * 3u, &degrees, &orientation_score, &error);
        if (status != LW_STATUS_OK) {
            fprintf(stderr, "document orientation failed: %s\n", error.message);
            goto cleanup;
        }
        if (!correct_page(&image, degrees)) {
            fprintf(stderr, "unable to rotate document image\n");
            goto cleanup;
        }
        printf("document_orientation=%u score=%.6f upright=%ux%u\n",
               degrees, orientation_score, image.width, image.height);
    }
    if (unwarp_path != NULL) {
        status = lw_document_unwarper_create(unwarp_path, &unwarper, &error);
        if (status == LW_STATUS_OK)
            status = lw_document_unwarper_run_bgr_u8(unwarper, image.pixels, image.byte_count,
                image.width, image.height, image.width * 3u, image.pixels, image.byte_count,
                image.width * 3u, &error);
        if (status != LW_STATUS_OK) {
            fprintf(stderr, "document unwarping failed: %s: %s\n",
                    lw_status_string(status), error.message);
            goto cleanup;
        }
        lw_document_unwarper_free(unwarper);
        unwarper = NULL;
        printf("document_unwarped=%ux%u coordinates=unwarped\n", image.width, image.height);
    }
    lw_ocr_options_init(&options);
    options.recognizer.target_width = rec_max_width;
    status = lw_ocr_create_with_character_filter(argv[1], argv[2], argv[3], argv[4],
                                                  allowed, blocked, &options, &ocr, &error);
    if (status != LW_STATUS_OK) {
        fprintf(stderr, "create failed: %s: %s\n", lw_status_string(status), error.message);
        goto cleanup;
    }
    lw_ocr_info_init(&info);
    if (lw_ocr_get_info(ocr, &info) != LW_STATUS_OK || info.max_line_capacity == 0u ||
        info.max_text_capacity == 0u ||
        !allocation_fits(info.max_line_capacity, sizeof(*lines)) ||
        !allocation_fits(info.max_text_capacity, sizeof(*text))) {
        fprintf(stderr, "unable to query OCR capacities\n");
        goto cleanup;
    }
    lines = (lw_ocr_line*)calloc(info.max_line_capacity, sizeof(*lines));
    text = (char*)malloc((size_t)info.max_text_capacity);
    if (lines == NULL || text == NULL) {
        fprintf(stderr, "unable to allocate OCR output buffers\n");
        goto cleanup;
    }
    lw_ocr_result_init(&result);
    lw_error_init(&error);
    status = lw_ocr_run_bgr_u8(ocr, image.pixels, image.byte_count, image.width, image.height,
                               image.width * 3u, lines, info.max_line_capacity, text,
                               info.max_text_capacity, &result, &error);
    if (status != LW_STATUS_OK) {
        fprintf(stderr, "OCR failed: %s: %s\n", lw_status_string(status), error.message);
        goto cleanup;
    }
    if (table_encoder != NULL && !print_table(table_encoder, table_decoder, &image, lines,
                                             result.line_count, text, result.required_text_capacity))
        goto cleanup;
    printf("config rec_max_width=%u adaptive=%s\n", rec_max_width,
           rec_max_width > 320u ? "yes" : "no");
    printf("lines=%u image=%ux%u detector_input=%ux%u\n", result.line_count, source_width,
           source_height, result.detector_resized_width, result.detector_resized_height);
    for (index = 0u; index < result.line_count; ++index) {
        lw_ocr_line* line = &lines[index];
        if (unwarp_path == NULL) {
            source_point(degrees, source_width, source_height, &line->box.x1, &line->box.y1);
            source_point(degrees, source_width, source_height, &line->box.x2, &line->box.y2);
            source_point(degrees, source_width, source_height, &line->box.x3, &line->box.y3);
            source_point(degrees, source_width, source_height, &line->box.x4, &line->box.y4);
        }
        printf("%u text=%s rec=%.6f det=%.6f cls=%u/%.6f rotate=%u "
               "[(%.1f,%.1f),(%.1f,%.1f),(%.1f,%.1f),(%.1f,%.1f)]\n",
               index, text + line->text_offset, line->recognition_score, line->box.score,
               line->classification_label, line->classification_score,
               line->applied_rotation_degrees, line->box.x1, line->box.y1, line->box.x2,
               line->box.y2, line->box.x3, line->box.y3, line->box.x4, line->box.y4);
    }
    return_code = 0;
cleanup:
    free(text);
    free(lines);
    lw_ocr_free(ocr);
    lw_document_orientation_free(orientation);
    lw_document_unwarper_free(unwarper);
    lw_example_ppm_image_free(&image);
    return return_code;
}

#if defined(_WIN32)
int main(void) {
    wchar_t** wide_argv;
    char** utf8_argv;
    int argc;
    int index;
    int result = 2;
    SetConsoleOutputCP(CP_UTF8);
    wide_argv = CommandLineToArgvW(GetCommandLineW(), &argc);
    if (wide_argv == NULL || argc <= 0)
        return 2;
    utf8_argv = (char**)calloc((size_t)argc, sizeof(*utf8_argv));
    if (utf8_argv == NULL) {
        LocalFree(wide_argv);
        return 2;
    }
    for (index = 0; index < argc; ++index) {
        int bytes = WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, wide_argv[index], -1, NULL,
                                        0, NULL, NULL);
        if (bytes <= 0)
            goto cleanup;
        utf8_argv[index] = (char*)malloc((size_t)bytes);
        if (utf8_argv[index] == NULL ||
            WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, wide_argv[index], -1,
                                utf8_argv[index], bytes, NULL, NULL) <= 0)
            goto cleanup;
    }
    result = demo_main(argc, utf8_argv);
cleanup:
    for (index = 0; index < argc; ++index)
        free(utf8_argv[index]);
    free(utf8_argv);
    LocalFree(wide_argv);
    return result;
}
#else
int main(int argc, char** argv) {
    return demo_main(argc, argv);
}
#endif
