#include "lw_infer.h"

/* Minimal DET example that prints source-image quadrilateral coordinates. */
#include "ppm_image.h"
#include "character_filter_args.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#  include <shellapi.h>
#endif

/* Keep allocation checks valid on both 32-bit and 64-bit targets without
 * triggering GCC's constant-range warning for uint32_t capacities. */
static int allocation_fits(uint64_t count, size_t element_size) {
    return element_size != 0u && count <= (uint64_t)(SIZE_MAX / element_size);
}

static void print_polygon(void* context, const lw_polygon_point* points,
                          uint32_t point_count, float score) {
    uint32_t* index = (uint32_t*)context;
    uint32_t i;
    printf("%u score=%.6f [", (*index)++, score);
    for (i = 0u; i < point_count; ++i)
        printf("%s(%.1f,%.1f)", i == 0u ? "" : ",", points[i].x, points[i].y);
    puts("]");
}

static uint32_t filter_layout_overlap(const float* regions, const int32_t* masks,
                                      int32_t* sorted, uint32_t count) {
    const uint32_t visual = (1u << 3) | (1u << 14) | (1u << 20) | (1u << 21);
    uint8_t dropped[300] = {0};
    uint32_t i, j, kept = 0u;
    for (i = 0u; i < count; ++i) {
        const float* a = regions + sorted[i] * 7;
        uint32_t cls_a = (uint32_t)a[0];
        double area_a = (double)(a[4] - a[2]) * (a[5] - a[3]);
        for (j = i + 1u; j < count && !dropped[i]; ++j) {
            const float* b = regions + sorted[j] * 7;
            uint32_t cls_b = (uint32_t)b[0];
            double area_b = (double)(b[4] - b[2]) * (b[5] - b[3]);
            double w = fmax(0.0, fmin(a[4], b[4]) - fmax(a[2], b[2]));
            double h = fmax(0.0, fmin(a[5], b[5]) - fmax(a[3], b[3]));
            double cover = w * h / fmin(area_a, area_b);
            unsigned visual_a = (visual >> cls_a) & 1u, visual_b = (visual >> cls_b) & 1u;
            if (dropped[j]) continue;
            if (cover > 0.5 && (cls_a == 15u || cls_b == 15u)) {
                dropped[i] = (uint8_t)(cls_a == 15u);
                dropped[j] = (uint8_t)(cls_b == 15u);
            } else if (cover > 0.7) {
                const int32_t* ma = masks + sorted[i] * 40000;
                const int32_t* mb = masks + sorted[j] * 40000;
                uint32_t k, area_ma = 0u, area_mb = 0u, shared = 0u, smaller;
                if (cls_a != cls_b && (visual_a || visual_b) &&
                    ((cls_a != 21u && cls_b != 21u) || (visual_a && visual_b))) continue;
                for (k = 0u; k < 40000u; ++k) {
                    area_ma += ma[k] != 0;
                    area_mb += mb[k] != 0;
                    shared += ma[k] != 0 && mb[k] != 0;
                }
                smaller = area_ma < area_mb ? area_ma : area_mb;
                if (smaller != 0u && shared * 10u < smaller * 7u) continue;
                dropped[area_a >= area_b ? j : i] = 1u;
            }
        }
    }
    for (i = 0u; i < count; ++i)
        if (!dropped[i]) sorted[kept++] = sorted[i];
    return kept;
}

static lw_status print_layout_polygon(const int32_t* mask, const lw_example_ppm_image* image,
                                      const float box[4]) {
    uint32_t count, i;
    lw_polygon_point* points;
    lw_status status = lw_document_layout_mask_polygon(
        mask, 40000u, image->width, image->height, box, NULL, 0u, &count);
    if (status != LW_STATUS_OK) return status;
    points = (lw_polygon_point*)malloc((size_t)count * sizeof(*points));
    if (points == NULL) return LW_STATUS_OUT_OF_MEMORY;
    status = lw_document_layout_mask_polygon(
        mask, 40000u, image->width, image->height, box, points, count, &count);
    if (status == LW_STATUS_OK) {
        printf(" polygon=[");
        for (i = 0u; i < count; ++i)
            printf("%s(%.2f,%.2f)", i == 0u ? "" : ",", points[i].x, points[i].y);
        printf("]");
    }
    free(points);
    return status;
}

static int print_layout(const char* model, const lw_example_ppm_image* image, int polygons) {
    lw_document_layout* layout = NULL;
    float regions[300u * 7u];
    int32_t* masks = NULL;
    int32_t count = 0, i;
    uint32_t displayed = 0u, reading_order = 0u;
    int32_t sorted[300];
    lw_error error;
    lw_status status;
    lw_error_init(&error);
    status = lw_document_layout_create(model, &layout, &error);
    if (status != LW_STATUS_OK) goto failed;
    masks = (int32_t*)malloc(300u * 200u * 200u * sizeof(*masks));
    if (masks == NULL) {
        fprintf(stderr, "unable to allocate layout masks\n");
        goto cleanup;
    }
    status = lw_document_layout_run_bgr_u8(layout, image->pixels, image->byte_count,
        image->width, image->height, image->width * 3u,
        regions, 300u * 7u, &count, masks, 300u * 200u * 200u, &error);
    if (status != LW_STATUS_OK) goto failed;
    if (count < 0 || count > 300) {
        fprintf(stderr, "invalid layout region count\n");
        goto cleanup;
    }
    for (i = 0; i < count; ++i) {
        const float* row = regions + i * 7;
        uint32_t slot = displayed;
        if (!(row[1] > 0.5f && row[0] >= 0.0f && row[0] < 25.0f && isfinite(row[2]) && isfinite(row[3]) &&
              isfinite(row[4]) && isfinite(row[5]))) continue;
        while (slot > 0u && regions[sorted[slot - 1u] * 7 + 6] > row[6]) {
            sorted[slot] = sorted[slot - 1u];
            --slot;
        }
        sorted[slot] = i;
        ++displayed;
    }
    {
        uint32_t kept = 0u;
        double limit = (image->width > image->height ? 0.82 : 0.93) *
                       (double)image->width * image->height;
        uint8_t large[300] = {0};
        uint32_t large_count = 0u;
        for (i = 0; i < (int32_t)displayed; ++i) {
            float* row = regions + sorted[i] * 7;
            row[2] = (float)fmax(0.0, nearbyint(row[2]));
            row[3] = (float)fmax(0.0, nearbyint(row[3]));
            row[4] = (float)fmin(image->width, nearbyint(row[4]));
            row[5] = (float)fmin(image->height, nearbyint(row[5]));
            large[i] = row[0] == 14.0f && (double)(row[4] - row[2]) * (row[5] - row[3]) > limit;
            large_count += large[i];
        }
        for (i = 0; i < (int32_t)displayed; ++i) {
            const float* row = regions + sorted[i] * 7;
            if (displayed > 1u && large_count < displayed && large[i]) continue;
            if (row[0] != 18.0f && row[4] - row[2] >= 6.0f && row[5] - row[3] >= 6.0f)
                sorted[kept++] = sorted[i];
        }
        displayed = kept;
    }
    displayed = filter_layout_overlap(regions, masks, sorted, displayed);
    for (i = 0; i < (int32_t)displayed; ++i) {
        /* DocLayoutV3 classes outside the page's main reading flow. */
        const uint32_t excluded = (1u << 2) | (1u << 3) | (1u << 7) | (1u << 8) |
            (1u << 9) | (1u << 10) | (1u << 12) | (1u << 13) | (1u << 14) |
            (1u << 21) | (1u << 24);
        const float* row = regions + sorted[i] * 7;
        uint32_t cls = (uint32_t)row[0];
        printf("class=%u score=%.6f order=", cls, row[1]);
        if ((excluded & (1u << cls)) == 0u) printf("%u", ++reading_order);
        else printf("-");
        printf(" box=[%.0f,%.0f,%.0f,%.0f]", row[2], row[3], row[4], row[5]);
        if (polygons) {
            status = print_layout_polygon(masks + sorted[i] * 40000, image, row + 2);
            if (status != LW_STATUS_OK) {
                fputc('\n', stdout);
                fprintf(stderr, "layout polygon failed: %s\n", lw_status_string(status));
                goto cleanup;
            }
        }
        fputc('\n', stdout);
    }
    printf("regions=%u candidates=%d image=%ux%u\n", displayed, count,
           image->width, image->height);
    free(masks);
    lw_document_layout_free(layout);
    return 0;

failed:
    fprintf(stderr, "layout failed: %s: %s\n", lw_status_string(status), error.message);
cleanup:
    free(masks);
    lw_document_layout_free(layout);
    return 1;
}

static lw_status write_layout_crop(const lw_example_ppm_image* image, const lw_layout_v4_region* region,
                                    const float deformation[5], const char* path) {
    lw_layout_correction correction;
    uint32_t w, h;
    uint64_t bytes, i;
    uint8_t* data;
    FILE* file;
    lw_status status = lw_document_layout_v4_rectify_bgr_u8(image->pixels, image->byte_count,
        image->width, image->height, image->width * 3u, region, deformation, NULL, 0u,
        &w, &h, &bytes, &correction);
    if (status != LW_STATUS_OK) return status;
    if (bytes == 0u) return LW_STATUS_INVALID_SHAPE;
    data = (uint8_t*)malloc((size_t)bytes);
    if (data == NULL) return LW_STATUS_OUT_OF_MEMORY;
    status = lw_document_layout_v4_rectify_bgr_u8(image->pixels, image->byte_count,
        image->width, image->height, image->width * 3u, region, deformation, data, bytes,
        &w, &h, &bytes, &correction);
    if (status != LW_STATUS_OK) { free(data); return status; }
    for (i = 0u; i < bytes; i += 3u) {
        uint8_t blue = data[i];
        data[i] = data[i + 2u];
        data[i + 2u] = blue;
    }
    file = lw_example_open_utf8(path, 1);
    if (file == NULL) { free(data); return LW_STATUS_IO_ERROR; }
    if (fprintf(file, "P6\n%u %u\n255\n", w, h) < 0 || fwrite(data, 1u, (size_t)bytes, file) != (size_t)bytes)
        status = LW_STATUS_IO_ERROR;
    if (fclose(file) != 0) status = LW_STATUS_IO_ERROR;
    free(data);
    if (status == LW_STATUS_OK)
        printf("crop=%ux%u correction=%s\n", w, h, correction == LW_LAYOUT_CORRECTION_HOMOGRAPHY ?
               "homography" : correction == LW_LAYOUT_CORRECTION_QUARTER_TURN ? "quarter-turn" : "none");
    return status;
}

static int print_layout_v4(const char* model, const lw_example_ppm_image* image,
                           uint32_t crop_index, const char* crop_path) {
    lw_document_layout* layout = NULL;
    lw_document_layout_v4_output* output = (lw_document_layout_v4_output*)malloc(sizeof(*output));
    lw_layout_v4_region regions[LW_DOCUMENT_LAYOUT_V4_QUERIES];
    uint32_t count, i, j;
    lw_error error;
    lw_status status = LW_STATUS_OUT_OF_MEMORY;
    lw_error_init(&error);
    if (output == NULL) goto cleanup;
    status = lw_document_layout_v4_create(model, NULL, &layout, &error);
    if (status != LW_STATUS_OK) goto cleanup;
    status = lw_document_layout_v4_run_bgr_u8(layout, image->pixels, image->byte_count,
        image->width, image->height, image->width * 3u, output, &error);
    if (status != LW_STATUS_OK) goto cleanup;
    status = lw_document_layout_v4_regions(output, image->width, image->height, 0.5f,
                                            regions, LW_DOCUMENT_LAYOUT_V4_QUERIES, &count);
    if (status != LW_STATUS_OK) goto cleanup;
    printf("deformation roll=%.6g confidence=%.6g shear=%.6g keystone=(%.6g,%.6g)\n",
           output->deformation[0], output->deformation[1], output->deformation[2],
           output->deformation[3], output->deformation[4]);
    for (i = 0u; i < count; ++i) {
        const lw_layout_v4_region* region = &regions[i];
        printf("class=%u score=%.6f order=", region->class_id, region->score);
        if (region->reading_order != 0u) printf("%u", region->reading_order);
        else putchar('-');
        printf(" box=[%d,%d,%d,%d] polygon=[", region->bounds[0], region->bounds[1],
               region->bounds[2], region->bounds[3]);
        for (j = 0u; j < 4u; ++j)
            printf("%s(%.2f,%.2f)", j == 0u ? "" : ",", region->corners[j].x, region->corners[j].y);
        printf("] index=%u\n", i + 1u);
    }
    printf("regions=%u candidates=%d image=%ux%u\n", count, output->count, image->width, image->height);
    if (crop_index > count) {
        fprintf(stderr, "region index %u exceeds the %u listed regions\n", crop_index, count);
        status = LW_STATUS_OUT_OF_BOUNDS;
    } else if (crop_path != NULL) {
        status = write_layout_crop(image, &regions[crop_index - 1u], output->deformation, crop_path);
    }
cleanup:
    if (status != LW_STATUS_OK)
        fprintf(stderr, "layout V4 failed: %s: %s\n", lw_status_string(status), error.message);
    free(output);
    lw_document_layout_free(layout);
    return status == LW_STATUS_OK ? 0 : 1;
}

typedef struct seal_recognition_context {
    const lw_example_ppm_image* image;
    lw_recognizer* recognizer;
    char* text;
    uint64_t text_capacity;
    uint8_t* crop;
    uint64_t crop_capacity;
    uint32_t lines;
    lw_status status;
    lw_error error;
} seal_recognition_context;

static void recognize_seal_polygon(void* opaque, const lw_polygon_point* points,
                                    uint32_t point_count, float score) {
    seal_recognition_context* context = (seal_recognition_context*)opaque;
    const lw_example_ppm_image* image = context->image;
    uint32_t width, height, stride = image->width * 3u;
    uint64_t bytes;
    lw_recognition_result result;
    if (context->status != LW_STATUS_OK) return;
    context->status = lw_seal_rectify_bgr_u8(image->pixels, image->byte_count,
        image->width, image->height, stride, points, point_count, NULL, 0u,
        &width, &height, &bytes);
    if (context->status != LW_STATUS_OK) return;
    if (width > UINT32_MAX / 3u || bytes > SIZE_MAX) {
        context->status = LW_STATUS_OUT_OF_BOUNDS;
        return;
    }
    if (bytes > context->crop_capacity) {
        uint8_t* resized = (uint8_t*)realloc(context->crop, (size_t)bytes);
        if (resized == NULL) {
            context->status = LW_STATUS_OUT_OF_MEMORY;
            return;
        }
        context->crop = resized;
        context->crop_capacity = bytes;
    }
    context->status = lw_seal_rectify_bgr_u8(image->pixels, image->byte_count,
        image->width, image->height, stride, points, point_count, context->crop,
        context->crop_capacity, &width, &height, &bytes);
    if (context->status != LW_STATUS_OK) return;
    lw_recognition_result_init(&result);
    context->status = lw_recognizer_recognize_bgr_u8(context->recognizer, context->crop,
        bytes, width, height, width * 3u, context->text, context->text_capacity,
        &result, &context->error);
    if (context->status == LW_STATUS_OK && result.score < 0.95f) {
        uint32_t rw, rh;
        uint64_t needed;
        lw_status retry = lw_seal_rectify_rectangle_bgr_u8(image->pixels, image->byte_count,
            image->width, image->height, stride, points, point_count, NULL, 0u, &rw, &rh, &needed);
        if (retry == LW_STATUS_OK && rw <= UINT32_MAX / 3u && needed <= SIZE_MAX &&
            (rw != width || rh != height)) {
            uint8_t* alternative = (uint8_t*)malloc((size_t)needed);
            char* text = (char*)malloc((size_t)context->text_capacity);
            lw_recognition_result fallback;
            lw_error error;
            lw_error_init(&error);
            lw_recognition_result_init(&fallback);
            if (alternative != NULL && text != NULL &&
                lw_seal_rectify_rectangle_bgr_u8(image->pixels, image->byte_count,
                    image->width, image->height, stride, points, point_count, alternative,
                    needed, &rw, &rh, &needed) == LW_STATUS_OK &&
                lw_recognizer_recognize_bgr_u8(context->recognizer, alternative, needed,
                    rw, rh, rw * 3u, text, context->text_capacity, &fallback, &error) == LW_STATUS_OK &&
                fallback.score > result.score) {
                memcpy(context->text, text, strlen(text) + 1u);
                result = fallback;
                width = rw;
                height = rh;
            }
            free(text);
            free(alternative);
        }
    }
    if (context->status == LW_STATUS_OK)
        printf("%u text=%s rec=%.6f det=%.6f crop=%ux%u\n", context->lines++,
               context->text, result.score, score, width, height);
}

static int recognize_seal(lw_detector* detector, const lw_example_ppm_image* image,
                          const char* model, const char* dictionary,
                          const char* allowed, const char* blocked) {
    seal_recognition_context context = {0};
    lw_recognizer_info info;
    lw_detection_result result;
    lw_error detection_error;
    lw_status status;
    context.image = image;
    lw_error_init(&context.error);
    context.status = lw_recognizer_create_with_character_filter(model, dictionary, allowed, blocked,
        NULL, &context.recognizer, &context.error);
    if (context.status != LW_STATUS_OK) goto cleanup;
    lw_recognizer_info_init(&info);
    context.status = lw_recognizer_get_info(context.recognizer, &info);
    if (context.status != LW_STATUS_OK) goto cleanup;
    if (info.max_text_capacity == 0u || info.max_text_capacity > SIZE_MAX) {
        context.status = LW_STATUS_OUT_OF_BOUNDS;
        goto cleanup;
    }
    context.text_capacity = info.max_text_capacity;
    context.text = (char*)malloc((size_t)context.text_capacity);
    if (context.text == NULL) {
        context.status = LW_STATUS_OUT_OF_MEMORY;
        goto cleanup;
    }
    lw_detection_result_init(&result);
    lw_error_init(&detection_error);
    status = lw_seal_detector_detect_bgr_u8(detector, image->pixels, image->byte_count,
        image->width, image->height, image->width * 3u, recognize_seal_polygon,
        &context, &result, &detection_error);
    if (status != LW_STATUS_OK && context.status == LW_STATUS_OK) {
        context.status = status;
        context.error = detection_error;
    }
    if (context.status == LW_STATUS_OK)
        printf("lines=%u polygons=%u image=%ux%u\n", context.lines, result.box_count,
               image->width, image->height);
cleanup:
    if (context.status != LW_STATUS_OK)
        fprintf(stderr, "seal recognition failed: %s: %s\n",
                lw_status_string(context.status), context.error.message);
    free(context.crop);
    free(context.text);
    lw_recognizer_free(context.recognizer);
    return context.status == LW_STATUS_OK ? 0 : 1;
}

static int demo_main(int argc, char** argv) {
    lw_detector* detector = NULL;
    lw_detector_info info;
    lw_detection_result detection;
    lw_detection_box* boxes = NULL;
    lw_error error;
    lw_example_ppm_image image;
    lw_status status;
    const char* allowed = NULL;
    const char* blocked = NULL;
    int valid_filter = lw_example_parse_character_filter(&argc, argv, 6, &allowed, &blocked);
    int seal_rec = argc == 6 && strcmp(argv[3], "--seal-rec") == 0;
    int seal = seal_rec || (argc == 4 && strcmp(argv[3], "--seal") == 0);
    int layout_polygons = argc == 4 && strcmp(argv[3], "--layout-polygons") == 0;
    int layout = layout_polygons || (argc == 4 && strcmp(argv[3], "--layout") == 0);
    int layout_v4 = (argc == 4 || argc == 7) && strcmp(argv[3], "--layout-v4") == 0;
    uint32_t crop_index = 0u;
    uint32_t index;
    int return_code = 1;
    memset(&image, 0, sizeof(image));
    if (!valid_filter || (!seal_rec && (allowed != NULL || blocked != NULL)) ||
        (argc != 3 && !seal && !layout && !layout_v4) ||
        (layout_v4 && argc == 7 && (strcmp(argv[4], "--rectify-region") != 0 ||
                                  !lw_example_parse_positive_u32(argv[5], &crop_index)))) {
        fprintf(stderr, "usage: lw-detect-ppm <model> <image.ppm> [--seal|--layout|--layout-polygons|--seal-rec <rec-model> <dict> [--allow-chars UTF8] [--block-chars UTF8]|--layout-v4 [--rectify-region <index> <crop.ppm>]]\n");
        return 2;
    }
    if (!lw_example_ppm_image_load_bgr(argv[2], &image) || image.width > UINT32_MAX / 3u) {
        fprintf(stderr, "invalid P6 PPM image: %s\n", argv[2]);
        goto cleanup;
    }
    lw_error_init(&error);
    if (layout) {
        return_code = print_layout(argv[1], &image, layout_polygons);
        goto cleanup;
    }
    if (layout_v4) {
        return_code = print_layout_v4(argv[1], &image, crop_index, argc == 7 ? argv[6] : NULL);
        goto cleanup;
    }
    status = seal ? lw_seal_detector_create(argv[1], &detector, &error)
                  : lw_detector_create(argv[1], NULL, &detector, &error);
    if (status != LW_STATUS_OK) {
        fprintf(stderr, "create failed: %s: %s\n", lw_status_string(status), error.message);
        goto cleanup;
    }
    if (seal_rec) {
        return_code = recognize_seal(detector, &image, argv[4], argv[5], allowed, blocked);
        goto cleanup;
    }
    if (seal) {
        index = 0u;
        lw_detection_result_init(&detection);
        status = lw_seal_detector_detect_bgr_u8(detector, image.pixels, image.byte_count,
            image.width, image.height, image.width * 3u, print_polygon, &index, &detection, &error);
        if (status != LW_STATUS_OK) {
            fprintf(stderr, "detection failed: %s: %s\n", lw_status_string(status), error.message);
            goto cleanup;
        }
        printf("polygons=%u image=%ux%u resized=%ux%u\n", detection.box_count,
               image.width, image.height, detection.resized_width, detection.resized_height);
        return_code = 0;
        goto cleanup;
    }
    lw_detector_info_init(&info);
    status = lw_detector_get_info(detector, &info);
    if (status != LW_STATUS_OK || info.max_candidates == 0u ||
        !allocation_fits(info.max_candidates, sizeof(*boxes))) {
        fprintf(stderr, "unable to read detector limits\n");
        goto cleanup;
    }
    boxes = (lw_detection_box*)calloc(info.max_candidates, sizeof(*boxes));
    if (boxes == NULL) {
        fprintf(stderr, "unable to allocate detection box buffer\n");
        goto cleanup;
    }
    lw_detection_result_init(&detection);
    lw_error_init(&error);
    status = lw_detector_detect_bgr_u8(detector, image.pixels, image.byte_count, image.width,
                                       image.height, image.width * 3u, boxes, info.max_candidates,
                                       &detection, &error);
    if (status != LW_STATUS_OK) {
        fprintf(stderr, "detection failed: %s: %s\n", lw_status_string(status), error.message);
        goto cleanup;
    }
    printf("boxes=%u image=%ux%u resized=%ux%u\n", detection.box_count, image.width, image.height,
           detection.resized_width, detection.resized_height);
    for (index = 0u; index < detection.box_count; ++index) {
        const lw_detection_box* box = &boxes[index];
        printf("%u score=%.6f [(%.1f,%.1f),(%.1f,%.1f),(%.1f,%.1f),(%.1f,%.1f)]\n", index,
               box->score, box->x1, box->y1, box->x2, box->y2, box->x3, box->y3, box->x4, box->y4);
    }
    return_code = 0;

cleanup:
    free(boxes);
    lw_detector_free(detector);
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
