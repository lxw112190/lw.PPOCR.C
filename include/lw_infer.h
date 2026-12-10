#ifndef LW_INFER_H
#define LW_INFER_H

/*
 * Public C ABI for model loading and PP-OCR inference.
 *
 * Keep this header usable from both C and C++. Public option/info/result
 * structures start with struct_size so a caller and a newer library can evolve
 * layouts safely. Stable options, output metadata, and result structures copy
 * only the common prefix advertised by struct_size. Array element records
 * lw_detection_box and lw_ocr_line
 * intentionally omit struct_size because their capacities are carried by the
 * surrounding result structures. Handles are opaque, and caller-provided buffers
 * never cross an allocator boundary; this is especially important for DLL users
 * on Windows.
 */

#include <stdint.h>

#if defined(_WIN32) && defined(LW_PPOCR_C_SHARED)
#  if defined(LW_PPOCR_C_BUILD)
#    define LW_API __declspec(dllexport)
#  else
#    define LW_API __declspec(dllimport)
#  endif
#elif defined(LW_PPOCR_C_SHARED) && defined(__GNUC__) && __GNUC__ >= 4
#  define LW_API __attribute__((visibility("default")))
#else
#  define LW_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define LW_ERROR_MESSAGE_CAPACITY 256u
#define LW_MAX_DIMS 8u

typedef enum lw_status {
    LW_STATUS_OK = 0,
    LW_STATUS_INVALID_ARGUMENT = 1,
    LW_STATUS_IO_ERROR = 2,
    LW_STATUS_OUT_OF_MEMORY = 3,
    LW_STATUS_INVALID_FORMAT = 4,
    LW_STATUS_UNSUPPORTED_VERSION = 5,
    LW_STATUS_OUT_OF_BOUNDS = 6,
    LW_STATUS_CHECKSUM_MISMATCH = 7,
    LW_STATUS_UNSUPPORTED = 8,
    LW_STATUS_INVALID_SHAPE = 9,
    LW_STATUS_MEMORY_LIMIT = 10
} lw_status;

typedef enum lw_dtype {
    LW_DTYPE_F32 = 1,
    LW_DTYPE_I32 = 2,
    LW_DTYPE_I64 = 3,
    LW_DTYPE_U8 = 4
} lw_dtype;

/* Output ordering policy. Horizontal LTR is the legacy default. */
typedef enum lw_reading_order {
    LW_READING_ORDER_HORIZONTAL_LTR = 0,
    LW_READING_ORDER_VERTICAL_RTL = 1,
    LW_READING_ORDER_VERTICAL_LTR = 2
} lw_reading_order;

/* Functions return a stable status code. The optional error object adds a
 * human-readable diagnostic and must be initialized before the first call. */
typedef struct lw_error {
    uint32_t struct_size;
    int32_t code;
    char message[LW_ERROR_MESSAGE_CAPACITY];
} lw_error;

/* Low-level model/session API. A model owns validated file bytes; a session
 * borrows that model and owns concrete shapes plus reusable workspace. */
typedef struct lw_model_options {
    uint32_t struct_size;
    uint32_t reserved;
    uint64_t max_file_size;
} lw_model_options;

typedef struct lw_model_info {
    uint32_t struct_size;
    uint16_t format_major;
    uint16_t format_minor;
    uint32_t tensor_count;
    uint32_t node_count;
    uint32_t input_count;
    uint32_t output_count;
    uint64_t file_size;
    uint64_t weight_size;
    uint64_t workspace_size;
    uint64_t content_checksum;
} lw_model_info;

typedef struct lw_tensor_desc {
    uint32_t struct_size;
    uint32_t dtype;
    uint32_t rank;
    uint32_t reserved;
    int32_t dimensions[LW_MAX_DIMS];
} lw_tensor_desc;

typedef struct lw_session_options {
    uint32_t struct_size;
    uint32_t reserved;
    uint64_t max_workspace_size;
    uint64_t max_tensor_size;
} lw_session_options;

typedef struct lw_session_info {
    uint32_t struct_size;
    uint32_t tensor_count;
    uint32_t input_count;
    uint32_t output_count;
    uint64_t workspace_size;
} lw_session_info;

/* REC consumes one cropped text line. target_width selects the model's dynamic
 * width, and required_text_capacity includes the trailing NUL byte. */
typedef struct lw_recognizer_options {
    uint32_t struct_size;
    uint32_t target_width;
    uint32_t reserved0;
    uint32_t reserved1;
    uint64_t max_model_file_size;
    uint64_t max_workspace_size;
    uint64_t max_tensor_size;
    uint64_t max_image_pixels;
} lw_recognizer_options;

typedef struct lw_recognizer_info {
    uint32_t struct_size;
    uint32_t target_width;
    uint32_t input_height;
    uint32_t time_steps;
    uint32_t class_count;
    uint32_t reserved;
    uint64_t max_text_capacity;
    uint64_t workspace_size;
} lw_recognizer_info;

typedef struct lw_recognition_result {
    uint32_t struct_size;
    uint32_t emitted_count;
    float score;
    uint32_t resized_width;
    uint32_t time_steps;
    uint32_t reserved;
    uint64_t required_text_capacity;
} lw_recognition_result;

/* CLS predicts text orientation. orientation_degrees is derived from label and
 * is informational; the composed OCR policy decides whether to rotate. */
typedef struct lw_classifier_options {
    uint32_t struct_size;
    uint32_t reserved;
    uint64_t max_model_file_size;
    uint64_t max_workspace_size;
    uint64_t max_tensor_size;
    uint64_t max_image_pixels;
} lw_classifier_options;

typedef struct lw_classifier_info {
    uint32_t struct_size;
    uint32_t input_width;
    uint32_t input_height;
    uint32_t class_count;
    uint64_t workspace_size;
} lw_classifier_info;

typedef struct lw_classification_result {
    uint32_t struct_size;
    uint32_t label;
    float score;
    uint32_t resized_width;
    uint32_t orientation_degrees;
    uint32_t reserved;
} lw_classification_result;

/* DET returns clockwise source-image quadrilaterals in reading order. Limits
 * are explicit so input size and candidate memory remain bounded. */
typedef struct lw_detector_options {
    uint32_t struct_size;
    uint32_t limit_side_length;
    uint32_t max_candidates;
    uint32_t use_dilation;
    float bitmap_threshold;
    float box_threshold;
    float unclip_ratio;
    uint32_t reserved;
    uint64_t max_model_file_size;
    uint64_t max_workspace_size;
    uint64_t max_tensor_size;
    uint64_t max_image_pixels;
} lw_detector_options;

typedef struct lw_detector_info {
    uint32_t struct_size;
    uint32_t limit_side_length;
    uint32_t max_candidates;
    uint32_t use_dilation;
    float bitmap_threshold;
    float box_threshold;
    float unclip_ratio;
    uint32_t reserved;
    uint64_t max_image_pixels;
} lw_detector_info;

typedef struct lw_detection_box {
    float x1;
    float y1;
    float x2;
    float y2;
    float x3;
    float y3;
    float x4;
    float y4;
    float score;
    uint32_t reserved;
} lw_detection_box;

typedef struct lw_polygon_point {
    float x;
    float y;
} lw_polygon_point;

/* Points are borrowed for the duration of the callback. Copy them to retain
 * them. The callback must not free or reenter the active detector. */
typedef void (*lw_seal_polygon_callback)(void* context, const lw_polygon_point* points,
                                         uint32_t point_count, float score);

typedef struct lw_detection_result {
    uint32_t struct_size;
    uint32_t box_count;
    uint32_t required_box_capacity;
    uint32_t resized_width;
    uint32_t resized_height;
    uint32_t reserved;
    float width_ratio;
    float height_ratio;
} lw_detection_result;

/* Full OCR composes DET, optional CLS and REC. Text is packed into one UTF-8
 * buffer; each line refers to it by text_offset/text_length, without NUL in
 * text_length. Pass both output buffers as NULL with zero capacities to query
 * the exact required capacities. */
typedef struct lw_ocr_options {
    uint32_t struct_size;
    uint32_t use_direction_classification;
    float classifier_threshold;
    /* Number of independent CLS/REC workers used after DET. Zero selects the
     * platform default (online CPUs capped at 8 on native 64-bit, 1 on x86
     * and WebAssembly). */
    uint32_t worker_count;
    uint64_t max_crop_pixels;
    lw_detector_options detector;
    lw_classifier_options classifier;
    lw_recognizer_options recognizer;
} lw_ocr_options;

typedef struct lw_ocr_info {
    uint32_t struct_size;
    uint32_t use_direction_classification;
    uint32_t max_line_capacity;
    uint32_t worker_count;
    uint64_t max_text_capacity;
    uint64_t max_text_capacity_per_line;
    uint64_t max_crop_pixels;
} lw_ocr_info;

typedef struct lw_ocr_line {
    lw_detection_box box;
    float recognition_score;
    float classification_score;
    uint32_t classification_label;
    uint32_t applied_rotation_degrees;
    uint32_t emitted_count;
    uint32_t reserved;
    uint64_t text_offset;
    uint64_t text_length;
} lw_ocr_line;

typedef struct lw_ocr_result {
    uint32_t struct_size;
    uint32_t line_count;
    uint32_t required_line_capacity;
    uint32_t detected_count;
    uint32_t detector_resized_width;
    uint32_t detector_resized_height;
    uint32_t reserved0;
    uint32_t reserved1;
    uint64_t required_text_capacity;
} lw_ocr_result;

typedef struct lw_model lw_model;
typedef struct lw_session lw_session;
typedef struct lw_recognizer lw_recognizer;
typedef struct lw_classifier lw_classifier;
typedef struct lw_document_orientation lw_document_orientation;
typedef struct lw_document_unwarper lw_document_unwarper;
typedef struct lw_table_structure lw_table_structure;
typedef struct lw_document_layout lw_document_layout;
typedef struct lw_detector lw_detector;
typedef struct lw_ocr lw_ocr;

/* Always initialize options/info/result structures through these helpers.
 * This sets struct_size and keeps reserved fields at zero for ABI evolution. */
LW_API void lw_model_options_init(lw_model_options* options);
LW_API void lw_model_info_init(lw_model_info* info);
LW_API void lw_error_init(lw_error* error);
/* Auto-detect LWM or the supported official PP-OCRv6 ONNX subset by content.
 * ONNX is normalized to the existing IR; model_info describes that IR.
 * This does not change ABI layout or promise general ONNX operator support. */
LW_API lw_status lw_model_load(const char* path_utf8, const lw_model_options* options,
                               lw_model** out_model, lw_error* error);
LW_API void lw_model_free(lw_model* model);
LW_API lw_status lw_model_get_info(const lw_model* model, lw_model_info* info);
LW_API void lw_tensor_desc_init(lw_tensor_desc* tensor);
LW_API void lw_session_options_init(lw_session_options* options);
LW_API void lw_session_info_init(lw_session_info* info);
LW_API lw_status lw_session_create(const lw_model* model, const lw_tensor_desc* inputs,
                                   uint32_t input_count, const lw_session_options* options,
                                   lw_session** out_session, lw_error* error);
LW_API void lw_session_free(lw_session* session);
LW_API lw_status lw_session_get_info(const lw_session* session, lw_session_info* info);
LW_API lw_status lw_session_get_output_desc(const lw_session* session, uint32_t output_index,
                                            lw_tensor_desc* output);
/* Run a graph with one float input and copy all float outputs in graph order.
 * Buffer lengths are in elements. Input and output buffers must not overlap. */
LW_API lw_status lw_session_run_outputs_f32(lw_session* session, const float* input,
                                            uint64_t input_count, float* const* outputs,
                                            const uint64_t* output_elements, uint32_t output_count,
                                            lw_error* error);
LW_API void lw_recognizer_options_init(lw_recognizer_options* options);
LW_API void lw_recognizer_info_init(lw_recognizer_info* info);
LW_API void lw_recognition_result_init(lw_recognition_result* result);
LW_API lw_status lw_recognizer_create(const char* model_path_utf8, const char* dictionary_path_utf8,
                                      const lw_recognizer_options* options,
                                      lw_recognizer** out_recognizer, lw_error* error);
/* Optional UTF-8 character lists applied before greedy CTC selection. NULL
 * allowed means unrestricted. An empty allowed list emits only CTC blanks.
 * Blocked characters take precedence. Lists are consumed during creation. */
LW_API lw_status lw_recognizer_create_with_character_filter(
    const char* model_path_utf8, const char* dictionary_path_utf8,
    const char* allowed_utf8, const char* blocked_utf8,
    const lw_recognizer_options* options, lw_recognizer** out_recognizer, lw_error* error);
LW_API void lw_recognizer_free(lw_recognizer* recognizer);
LW_API lw_status lw_recognizer_get_info(const lw_recognizer* recognizer, lw_recognizer_info* info);
LW_API lw_status lw_recognizer_recognize_bgr_u8(lw_recognizer* recognizer, const uint8_t* source,
                                                uint64_t source_byte_count, uint32_t source_width,
                                                uint32_t source_height, uint32_t source_stride,
                                                char* text_utf8, uint64_t text_capacity,
                                                lw_recognition_result* result, lw_error* error);
/* A collapsed CTC token in visual order. The column interval is half-open.
 * text_utf8 is borrowed for the duration of the callback. Score is the
 * probability at the first column of the run. */
typedef struct lw_ctc_span {
    const char* text_utf8;
    uint32_t text_bytes;
    uint32_t start_column;
    uint32_t end_column;
    float score;
} lw_ctc_span;

/* For full OCR, calls can arrive concurrently and out of line order. Calls for
 * an individual line stay ordered. Copy any required text before returning. */
typedef void (*lw_ctc_span_callback)(void* context, uint32_t line_index,
                                    const lw_ctc_span* span, uint32_t time_steps,
                                    uint32_t resized_width, uint32_t tensor_width);

/* Estimate one character quadrilateral in the line's source image. Pass the
 * adjacent visual spans, or NULL at either edge. Only their columns are read.
 * rotation_degrees is the applied text-line classification rotation (0/180). */
LW_API lw_status lw_ctc_estimate_character_box(
    const lw_detection_box* box, uint32_t rotation_degrees,
    const lw_ctc_span* span, const lw_ctc_span* previous, const lw_ctc_span* next,
    uint32_t time_steps, uint32_t resized_width, uint32_t tensor_width,
    lw_polygon_point corners[4]);

/* Pass a NULL options pointer for default recognition. With replace_filter
 * set to 1 the supplied UTF-8 sets replace the handle's defaults for this run.
 * Two NULL sets clear the defaults. An empty allowed set permits only blank.
 * Discard callback data if the operation reports an error. */
typedef struct lw_recognition_run_options {
    uint32_t struct_size;
    uint32_t replace_filter;
    const char* allowed_utf8;
    const char* blocked_utf8;
    lw_ctc_span_callback alignment;
    void* alignment_context;
} lw_recognition_run_options;

LW_API lw_status lw_recognizer_recognize_bgr_u8_with_options(
    lw_recognizer* recognizer, const uint8_t* source, uint64_t source_byte_count,
    uint32_t source_width, uint32_t source_height, uint32_t source_stride,
    char* text_utf8, uint64_t text_capacity, lw_recognition_result* result,
    const lw_recognition_run_options* options, lw_error* error);

LW_API void lw_classifier_options_init(lw_classifier_options* options);
LW_API void lw_classifier_info_init(lw_classifier_info* info);
LW_API void lw_classification_result_init(lw_classification_result* result);
LW_API lw_status lw_classifier_create(const char* model_path_utf8,
                                      const lw_classifier_options* options,
                                      lw_classifier** out_classifier, lw_error* error);
LW_API void lw_classifier_free(lw_classifier* classifier);
/* Optional PP-LCNet document stage. Degrees describe the clockwise rotation
 * of the input page relative to upright. One handle serves one call at a time. */
/* UVDoc transforms BGR8 into BGR8 at the original image size.
 * Buffers may alias. Use a separate handle per concurrent invocation. */
LW_API lw_status lw_document_unwarper_create(const char* model_path_utf8,
                                             lw_document_unwarper** out, lw_error* error);
LW_API void lw_document_unwarper_free(lw_document_unwarper* unwarper);
/* Create from the paired encoder.onnx and decoder.bin prepared from SLANet_plus.
 * The decoder bytes are copied. Use a separate handle for concurrent runs. */
/* PP-DocLayoutV3 takes normalized RGB NCHW [1,3,800,800].
 * im_shape and scale_factor are the model metadata inputs, in height/width order.
 * Detection rows contain class, score, x0, y0, x1, y1 and reading order.
 * The caller supplies 300*7 floats, one count, and 300*200*200 int32 mask values.
 * Buffers may not overlap. One handle must not be used by concurrent calls. */
LW_API lw_status lw_document_layout_create(const char* model_path, lw_document_layout** out,
                                           lw_error* error);
LW_API void lw_document_layout_free(lw_document_layout* layout);
LW_API lw_status lw_document_layout_run_f32(
    lw_document_layout* layout, const float* image, uint64_t image_elements,
    const float im_shape[2], const float scale_factor[2], float* detections,
    uint64_t detection_elements, int32_t* count, int32_t* masks,
    uint64_t mask_elements, lw_error* error);

/* Resize BGR to 800x800 with bicubic sampling. Box coordinates are returned
 * in source image pixels. Mask grids remain in model output coordinates. */
LW_API lw_status lw_document_layout_run_bgr_u8(
    lw_document_layout* layout, const uint8_t* source, uint64_t source_bytes,
    uint32_t width, uint32_t height, uint32_t stride, float* detections,
    uint64_t detection_elements, int32_t* count, int32_t* masks,
    uint64_t mask_elements, lw_error* error);

/* Extract the dominant external contour from a 200x200 layout mask.
 * Box and polygon use source image coordinates. An empty mask uses the box.
 * Pass NULL points and zero capacity to query the required point count. */
LW_API lw_status lw_document_layout_mask_polygon(
    const int32_t* mask, uint64_t mask_elements, uint32_t width, uint32_t height,
    const float box[4], lw_polygon_point* points, uint32_t capacity, uint32_t* count);

#define LW_DOCUMENT_LAYOUT_V4_QUERIES 300u

/* Raw PP-DocLayoutV4 outputs. Each detection has class, score, and four
 * (x,y) corners in source pixels. Relation logits are in model query order.
 * Deformation is rotation (degrees), confidence, shear (degrees), and
 * horizontal/vertical keystone. Allocate this buffer on the heap. */
typedef struct lw_document_layout_v4_output {
    float detections[LW_DOCUMENT_LAYOUT_V4_QUERIES][10];
    int32_t count;
    int64_t query_indices[LW_DOCUMENT_LAYOUT_V4_QUERIES];
    float precedence[LW_DOCUMENT_LAYOUT_V4_QUERIES][LW_DOCUMENT_LAYOUT_V4_QUERIES];
    float successor[LW_DOCUMENT_LAYOUT_V4_QUERIES][LW_DOCUMENT_LAYOUT_V4_QUERIES];
    float deformation[5];
} lw_document_layout_v4_output;

/* V4 handles use lw_document_layout_free. One caller at a time per handle.
 * create options are the same as for lw_session_create. */
LW_API lw_status lw_document_layout_v4_create(
    const char* model_path, const lw_session_options* options, lw_document_layout** out,
    lw_error* error);
LW_API lw_status lw_document_layout_v4_run_f32(
    lw_document_layout* layout, const float* rgb_nchw, uint64_t image_elements,
    const float im_shape[2], const float scale_factor[2], lw_document_layout_v4_output* out,
    lw_error* error);
LW_API lw_status lw_document_layout_v4_run_bgr_u8(
    lw_document_layout* layout, const uint8_t* source, uint64_t source_bytes,
    uint32_t width, uint32_t height, uint32_t stride, lw_document_layout_v4_output* out,
    lw_error* error);

typedef struct lw_layout_v4_region {
    uint32_t class_id;
    uint32_t reading_order; /* 1-based. Zero denotes a region outside the text flow. */
    float score;
    int32_t bounds[4]; /* left, top, right and bottom in source pixels; right/bottom exclusive. */
    lw_polygon_point corners[4];
} lw_layout_v4_region;

typedef enum lw_layout_correction {
    LW_LAYOUT_CORRECTION_NONE = 0,
    LW_LAYOUT_CORRECTION_QUARTER_TURN = 1,
    LW_LAYOUT_CORRECTION_HOMOGRAPHY = 2
} lw_layout_correction;

/* Plan a page correction using PP-DocLayoutV4 deformation. The 3x3 row-major
 * forward matrix is defined when the result is LW_LAYOUT_CORRECTION_HOMOGRAPHY. */
LW_API lw_layout_correction lw_document_layout_v4_plan_correction(
    uint32_t width, uint32_t height, const float deformation[5],
    uint32_t* quarter_turns, double homography[9]);

/* Decode and sort confident regions, then remove redundant detections.
 * Use NULL regions and zero capacity to query the count. */
LW_API lw_status lw_document_layout_v4_regions(
    const lw_document_layout_v4_output* output, uint32_t width, uint32_t height, float score_threshold,
    lw_layout_v4_region* regions, uint32_t capacity, uint32_t* count);

/* Run layout and decode regions without allocating the raw relation tensor in
 * the caller. Supply up to LW_DOCUMENT_LAYOUT_V4_QUERIES entries and five floats. */
LW_API lw_status lw_document_layout_v4_analyze_bgr_u8(
    lw_document_layout* layout, const uint8_t* source, uint64_t source_bytes,
    uint32_t width, uint32_t height, uint32_t stride, float score_threshold,
    lw_layout_v4_region* regions, uint32_t capacity, uint32_t* count,
    float deformation[5], lw_error* error);

/* Crop and straighten one region using the page deformation. A NULL deformation
 * gives a plain crop. Pixels outside the region are white. Pass NULL crop and
 * zero capacity to query packed BGR dimensions and bytes. Buffers may not overlap. */
LW_API lw_status lw_document_layout_v4_rectify_bgr_u8(
    const uint8_t* source, uint64_t source_bytes, uint32_t width, uint32_t height, uint32_t stride,
    const lw_layout_v4_region* region, const float deformation[5], uint8_t* crop, uint64_t capacity,
    uint32_t* crop_width, uint32_t* crop_height, uint64_t* crop_bytes, lw_layout_correction* correction);

LW_API lw_status lw_table_structure_create(
    const char* encoder_path, const uint8_t* decoder, uint64_t decoder_size,
    uint32_t width, uint32_t height, lw_table_structure** out, lw_error* error);
/* Load the bundled official SLANet_plus ONNX with its decoder Loop. */
LW_API lw_status lw_table_structure_create_onnx(
    const char* model_path, uint32_t input_width, uint32_t input_height,
    lw_table_structure** out, lw_error* error);
LW_API void lw_table_structure_free(lw_table_structure* table);
/* Use a 488 x 488 session. Outputs have capacity rows of 50 probabilities
 * and eight box coordinates mapped to source-image pixels (unclipped). */
LW_API lw_status lw_table_structure_run_bgr_u8(
    lw_table_structure* table, const uint8_t* source, uint64_t source_bytes,
    uint32_t width, uint32_t height, uint32_t stride, float* probabilities, float* boxes,
    uint32_t capacity, uint32_t* steps, lw_error* error);
/* Pass a normalized float32 NCHW image. Output arrays have capacity rows of
 * 50 token probabilities and 8 coordinates. Use 501 rows for the full budget.
 * The count includes EOS when present, and reaching capacity may truncate. */
LW_API lw_status lw_table_structure_run_f32(
    lw_table_structure* table, const float* nchw, uint64_t elements, float* probabilities,
    float* boxes, uint32_t capacity, uint32_t* steps, lw_error* error);
LW_API lw_status lw_document_unwarper_run_bgr_u8(
    lw_document_unwarper* unwarper, const uint8_t* source, uint64_t source_bytes,
    uint32_t width, uint32_t height, uint32_t source_stride,
    uint8_t* target, uint64_t target_bytes, uint32_t target_stride, lw_error* error);
/* Match each OCR line by rectangular IoU, breaking ties by corner distance.
 * Output is the cell's decoder step, or UINT32_MAX if there are no cells. */
LW_API lw_status lw_table_structure_match_lines(
    const float* probabilities, const float* boxes, uint32_t steps,
    const lw_ocr_line* lines, uint32_t line_count, uint32_t* cell_steps);
/* Fill cells using match_lines assignments. Escapes text, preserves input
 * line order and reports the required capacity including NUL. */
LW_API lw_status lw_table_structure_format_html_with_text(
    const float* probabilities, uint32_t steps, const lw_ocr_line* lines,
    const uint32_t* assignment, uint32_t count, const char* text, uint64_t text_bytes,
    char* html, uint32_t capacity, uint32_t* required);
/* Format pinned SLANet_plus token probabilities as a table skeleton.
 * Pass NULL and zero capacity to query the required bytes, including NUL. */
LW_API lw_status lw_table_structure_format_html(const float* probabilities, uint32_t steps,
                                                 char* html, uint32_t capacity,
                                                 uint32_t* required);
LW_API lw_status lw_document_orientation_create(const char* model_path_utf8,
                                                lw_document_orientation** out, lw_error* error);
LW_API void lw_document_orientation_free(lw_document_orientation* orientation);
LW_API lw_status lw_document_orientation_classify_bgr_u8(
    lw_document_orientation* orientation, const uint8_t* source, uint64_t source_bytes,
    uint32_t width, uint32_t height, uint32_t stride, uint32_t* degrees, float* score,
    lw_error* error);
/* Table classifier labels: 0 = wired, 1 = wireless. Use the same free function. */
LW_API lw_status lw_table_classifier_create(const char* model_path_utf8,
                                            lw_document_orientation** out, lw_error* error);
LW_API lw_status lw_table_classifier_classify_bgr_u8(
    lw_document_orientation* classifier, const uint8_t* source, uint64_t source_bytes,
    uint32_t width, uint32_t height, uint32_t stride, uint32_t* label, float* score,
    lw_error* error);
LW_API lw_status lw_classifier_get_info(const lw_classifier* classifier, lw_classifier_info* info);
LW_API lw_status lw_classifier_classify_bgr_u8(lw_classifier* classifier, const uint8_t* source,
                                               uint64_t source_byte_count, uint32_t source_width,
                                               uint32_t source_height, uint32_t source_stride,
                                               lw_classification_result* result, lw_error* error);
LW_API void lw_detector_options_init(lw_detector_options* options);
LW_API void lw_detector_info_init(lw_detector_info* info);
LW_API void lw_detection_result_init(lw_detection_result* result);
/* Rectify a seal polygon in source coordinates into a packed BGR text line.
 * Pass NULL crop and zero capacity to query its dimensions and byte count. */
LW_API lw_status lw_seal_rectify_bgr_u8(
    const uint8_t* source, uint64_t source_bytes, uint32_t width, uint32_t height, uint32_t stride,
    const lw_polygon_point* polygon, uint32_t point_count, uint8_t* crop, uint64_t crop_capacity,
    uint32_t* crop_width, uint32_t* crop_height, uint64_t* crop_bytes);

/* Produce the minimum-area rectangle crop for recognition retry. */
LW_API lw_status lw_seal_rectify_rectangle_bgr_u8(
    const uint8_t* source, uint64_t source_bytes, uint32_t width, uint32_t height, uint32_t stride,
    const lw_polygon_point* polygon, uint32_t point_count, uint8_t* crop, uint64_t crop_capacity,
    uint32_t* crop_width, uint32_t* crop_height, uint64_t* crop_bytes);

/* Use PP-OCRv4 mobile seal preprocessing and DB thresholds.
 * Results from lw_detector_detect_bgr_u8 are quadrilaterals in source coordinates. */
LW_API lw_status lw_seal_detector_create(const char* model_path_utf8,
                                         lw_detector** out_detector, lw_error* error);
/* Stream seal contours in source coordinates. result->box_count gives the
 * number delivered, including before a later failure. Use a seal detector. */
LW_API lw_status lw_seal_detector_detect_bgr_u8(
    lw_detector* detector, const uint8_t* source, uint64_t source_byte_count,
    uint32_t source_width, uint32_t source_height, uint32_t source_stride,
    lw_seal_polygon_callback callback, void* context, lw_detection_result* result, lw_error* error);
LW_API lw_status lw_detector_create(const char* model_path_utf8, const lw_detector_options* options,
                                    lw_detector** out_detector, lw_error* error);
LW_API void lw_detector_free(lw_detector* detector);
LW_API lw_status lw_detector_get_info(const lw_detector* detector, lw_detector_info* info);
LW_API lw_status lw_detector_set_reading_order(lw_detector* detector, uint32_t reading_order,
                                               lw_error* error);
LW_API lw_status lw_detector_get_reading_order(const lw_detector* detector,
                                               uint32_t* reading_order, lw_error* error);
LW_API lw_status lw_detector_detect_bgr_u8(lw_detector* detector, const uint8_t* source,
                                           uint64_t source_byte_count, uint32_t source_width,
                                           uint32_t source_height, uint32_t source_stride,
                                           lw_detection_box* boxes, uint32_t box_capacity,
                                           lw_detection_result* result, lw_error* error);
LW_API void lw_ocr_options_init(lw_ocr_options* options);
LW_API void lw_ocr_info_init(lw_ocr_info* info);
LW_API void lw_ocr_result_init(lw_ocr_result* result);
LW_API lw_status lw_ocr_create(const char* detector_model_path_utf8,
                               const char* classifier_model_path_utf8,
                               const char* recognizer_model_path_utf8,
                               const char* dictionary_path_utf8, const lw_ocr_options* options,
                               lw_ocr** out_ocr, lw_error* error);
/* Applies the same recognition filter to every text-line worker. */
LW_API lw_status lw_ocr_create_with_character_filter(
    const char* detector_model_path_utf8, const char* classifier_model_path_utf8,
    const char* recognizer_model_path_utf8, const char* dictionary_path_utf8,
    const char* allowed_utf8, const char* blocked_utf8,
    const lw_ocr_options* options, lw_ocr** out_ocr, lw_error* error);
LW_API void lw_ocr_free(lw_ocr* ocr);
LW_API lw_status lw_ocr_get_info(const lw_ocr* ocr, lw_ocr_info* info);
LW_API lw_status lw_ocr_set_reading_order(lw_ocr* ocr, uint32_t reading_order, lw_error* error);
LW_API lw_status lw_ocr_get_reading_order(const lw_ocr* ocr, uint32_t* reading_order,
                                          lw_error* error);
LW_API lw_status lw_ocr_run_bgr_u8(lw_ocr* ocr, const uint8_t* source, uint64_t source_byte_count,
                                   uint32_t source_width, uint32_t source_height,
                                   uint32_t source_stride, lw_ocr_line* lines,
                                   uint32_t line_capacity, char* text_utf8, uint64_t text_capacity,
                                   lw_ocr_result* result, lw_error* error);
LW_API lw_status lw_ocr_run_bgr_u8_with_options(
    lw_ocr* ocr, const uint8_t* source, uint64_t source_byte_count, uint32_t source_width,
    uint32_t source_height, uint32_t source_stride, lw_ocr_line* lines,
    uint32_t line_capacity, char* text_utf8, uint64_t text_capacity, lw_ocr_result* result,
    const lw_recognition_run_options* options, lw_error* error);
LW_API const char* lw_status_string(lw_status status);

#ifdef __cplusplus
}
#endif

#endif
