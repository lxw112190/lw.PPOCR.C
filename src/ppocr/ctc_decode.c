#include "rec_internal.h"

/* UTF-8 dictionary loading and greedy CTC collapse for REC probabilities. */

#include "error_internal.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#  define WIN32_LEAN_AND_MEAN
#  include <windows.h>
#endif

#define LW_REC_MAX_DICTIONARY_SIZE (UINT64_C(1024) * UINT64_C(1024))

struct lw_rec_dictionary {
    uint32_t ref_count;
    uint8_t* bytes;
    uint32_t byte_count;
    uint32_t entry_count;
    int has_rtl;
    uint32_t* offsets;
    uint32_t* lengths;
};

#if defined(_WIN32)
static FILE* open_read_utf8(const char* path_utf8) {
    int wide_count;
    wchar_t* wide_path;
    FILE* file = NULL;
    wide_count = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path_utf8, -1, NULL, 0);
    if (wide_count <= 0) {
        return NULL;
    }
    wide_path = (wchar_t*)malloc((size_t)wide_count * sizeof(*wide_path));
    if (wide_path == NULL) {
        return NULL;
    }
    if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path_utf8, -1, wide_path, wide_count) >
            0 &&
        _wfopen_s(&file, wide_path, L"rb") != 0) {
        file = NULL;
    }
    free(wide_path);
    return file;
}
#else
static FILE* open_read_utf8(const char* path_utf8) {
    return fopen(path_utf8, "rb");
}
#endif

static int utf8_valid(const uint8_t* bytes, uint32_t count) {
    uint32_t index = 0u;
    while (index < count) {
        uint8_t first = bytes[index++];
        uint32_t continuation_count;
        uint32_t codepoint;
        uint32_t minimum;
        uint32_t continuation;
        if (first == 0u) {
            return 0;
        }
        if (first < 0x80u) {
            continue;
        }
        if (first >= 0xc2u && first <= 0xdfu) {
            continuation_count = 1u;
            codepoint = first & 0x1fu;
            minimum = 0x80u;
        } else if (first >= 0xe0u && first <= 0xefu) {
            continuation_count = 2u;
            codepoint = first & 0x0fu;
            minimum = 0x800u;
        } else if (first >= 0xf0u && first <= 0xf4u) {
            continuation_count = 3u;
            codepoint = first & 0x07u;
            minimum = 0x10000u;
        } else {
            return 0;
        }
        if (continuation_count > count - index) {
            return 0;
        }
        for (continuation = 0u; continuation < continuation_count; ++continuation) {
            uint8_t value = bytes[index++];
            if ((value & 0xc0u) != 0x80u) {
                return 0;
            }
            codepoint = (codepoint << 6) | (value & 0x3fu);
        }
        if (codepoint < minimum || codepoint > 0x10ffffu ||
            (codepoint >= 0xd800u && codepoint <= 0xdfffu)) {
            return 0;
        }
    }
    return 1;
}

/* Visual-to-logical reordering for OCR lines. Based on the implicit-level
 * algorithm in SimdPaddleOCR PaddleOcrBidi.cs (c24efb0, Apache-2.0).
 * Explicit embeddings, isolates and glyph mirroring are outside this step. */
enum bidi_type { B_L, B_R, B_AL, B_EN, B_AN, B_ES, B_ET, B_CS, B_NSM, B_WS, B_ON };

typedef struct bidi_char {
    uint8_t bytes[4];
    uint8_t length;
    uint8_t type;
    uint8_t level;
} bidi_char;

static uint32_t read_codepoint(const uint8_t* input, uint8_t* length) {
    uint32_t cp = input[0];
    uint8_t i;
    *length = cp < 0x80u ? 1u : cp < 0xe0u ? 2u : cp < 0xf0u ? 3u : 4u;
    if (*length > 1u) {
        cp &= 0x7fu >> *length;
        for (i = 1u; i < *length; ++i) cp = (cp << 6) | (input[i] & 0x3fu);
    }
    return cp;
}

static enum bidi_type bidi_class(uint32_t cp) {
    if ((cp >= '0' && cp <= '9') || (cp >= 0x6f0u && cp <= 0x6f9u)) return B_EN;
    if (cp == '+' || cp == '-') return B_ES;
    if (cp == '#' || cp == '$' || cp == '%' || cp == 0xb0u ||
        (cp >= 0xa2u && cp <= 0xa5u && cp != 0xa4u) || cp == 0x20acu) return B_ET;
    if (cp == ',' || cp == '.' || cp == ':' || cp == '/' || cp == 0x60cu) return B_CS;
    if (cp == ' ' || cp == 9u || cp == 0xa0u || cp == 0x3000u) return B_WS;
    if ((cp >= 0x660u && cp <= 0x669u) || cp == 0x66bu || cp == 0x66cu) return B_AN;
    if ((cp >= 0x64bu && cp <= 0x65fu) || cp == 0x670u ||
        (cp >= 0x6d6u && cp <= 0x6edu && cp != 0x6ddu && cp != 0x6deu &&
         cp != 0x6e5u && cp != 0x6e6u && cp != 0x6e9u) ||
        (cp >= 0x591u && cp <= 0x5bdu) || (cp >= 0x300u && cp <= 0x36fu)) return B_NSM;
    if ((cp >= 0x590u && cp <= 0x5ffu) || (cp >= 0x7c0u && cp <= 0x85fu) ||
        (cp >= 0xfb1du && cp <= 0xfb4fu)) return B_R;
    if ((cp >= 0x600u && cp <= 0x7bfu) || (cp >= 0x860u && cp <= 0x8ffu) ||
        (cp >= 0xfb50u && cp <= 0xfdffu) || (cp >= 0xfe70u && cp <= 0xfeffu)) return B_AL;
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z') ||
        (cp >= 0xc0u && cp <= 0x2afu && cp != 0xd7u && cp != 0xf7u)) return B_L;
    return B_ON;
}

static uint8_t bidi_strong(uint8_t type) {
    return type == B_EN || type == B_AN ? B_R : type;
}

lw_status lw_rec_dictionary_order_text(const lw_rec_dictionary* dictionary, char* text,
                                      size_t bytes, lw_error* error) {
    bidi_char* chars;
    size_t count = 0u, i = 0u, cursor = 0u;
    uint8_t paragraph = 0u, strong, boundary;
    int has_rtl = 0;
    int level;
    if (!dictionary->has_rtl || bytes < 2u) return LW_STATUS_OK;
    if (bytes > SIZE_MAX / sizeof(*chars) ||
        (chars = (bidi_char*)malloc(bytes * sizeof(*chars))) == NULL) {
        lw_set_error(error, LW_STATUS_OUT_OF_MEMORY, "unable to reorder OCR text");
        return LW_STATUS_OUT_OF_MEMORY;
    }
    while (cursor < bytes) {
        bidi_char* ch = &chars[count++];
        const uint8_t* input = (const uint8_t*)text + cursor;
        uint32_t cp = read_codepoint(input, &ch->length);
        ch->type = (uint8_t)bidi_class(cp);
        memcpy(ch->bytes, input, ch->length);
        cursor += ch->length;
        has_rtl |= ch->type == B_R || ch->type == B_AL;
    }
    if (!has_rtl) {
        free(chars);
        return LW_STATUS_OK;
    }
    for (i = 0u; i < count; ++i) {
        if (chars[i].type == B_L) break;
        if (chars[i].type == B_R || chars[i].type == B_AL) {
            paragraph = 1u;
            break;
        }
    }
    boundary = paragraph ? B_R : B_L;
    strong = boundary;
    for (i = 0u; i < count; ++i) {
        uint8_t type = chars[i].type;
        if (type == B_NSM) type = i == 0u ? boundary : chars[i - 1u].level;
        chars[i].level = type;
        if (type == B_L || type == B_R || type == B_AL) strong = type;
        if (type == B_EN && strong == B_AL) type = B_AN;
        chars[i].type = type == B_AL ? B_R : type;
    }
    for (i = 1u; i + 1u < count; ++i) {
        uint8_t before = chars[i - 1u].type, after = chars[i + 1u].type;
        if (before == after &&
            ((chars[i].type == B_ES && before == B_EN) ||
             (chars[i].type == B_CS && (before == B_EN || before == B_AN)))) {
            chars[i].type = before;
        }
    }
    for (i = 0u; i < count;) {
        size_t end = i;
        if (chars[i].type != B_ET) { ++i; continue; }
        while (end < count && chars[end].type == B_ET) ++end;
        if ((i > 0u && chars[i - 1u].type == B_EN) ||
            (end < count && chars[end].type == B_EN)) {
            while (i < end) chars[i++].type = B_EN;
        }
        i = end;
    }
    strong = boundary;
    for (i = 0u; i < count; ++i) {
        uint8_t type = chars[i].type;
        if (type == B_L || type == B_R) strong = type;
        else if (type == B_EN && strong == B_L) chars[i].type = B_L;
        else if (type == B_ES || type == B_ET || type == B_CS) chars[i].type = B_ON;
    }
    for (i = 0u; i < count;) {
        size_t end = i;
        uint8_t before, after;
        if (chars[i].type != B_ON && chars[i].type != B_WS) { ++i; continue; }
        while (end < count && (chars[end].type == B_ON || chars[end].type == B_WS)) ++end;
        before = i == 0u ? boundary : bidi_strong(chars[i - 1u].type);
        after = end == count ? boundary : bidi_strong(chars[end].type);
        while (i < end) chars[i++].type = before == after ? before : boundary;
    }
    for (i = 0u; i < count; ++i) {
        uint8_t type = chars[i].type;
        chars[i].level = type == B_R ? 1u : (type == B_L && !paragraph ? 0u : 2u);
    }
    for (i = count; i > 0u; --i) {
        uint8_t length;
        if (bidi_class(read_codepoint(chars[i - 1u].bytes, &length)) != B_WS) break;
        chars[i - 1u].level = paragraph;
    }
    for (level = 2; level >= 1; --level) {
        for (i = 0u; i < count;) {
            size_t begin = i, end;
            if (chars[i].level < level) { ++i; continue; }
            while (i < count && chars[i].level >= level) ++i;
            end = i;
            while (begin < --end) {
                bidi_char tmp = chars[begin];
                chars[begin++] = chars[end];
                chars[end] = tmp;
            }
        }
    }
    cursor = 0u;
    for (i = 0u; i < count; ++i) {
        memcpy(text + cursor, chars[i].bytes, chars[i].length);
        cursor += chars[i].length;
    }
    free(chars);
    return LW_STATUS_OK;
}

static int count_entries(const uint8_t* bytes, uint32_t count, uint32_t start, uint32_t* result) {
    uint32_t entries = 0u;
    uint32_t cursor = start;
    int has_non_empty_label = 0;
    while (cursor < count) {
        uint32_t end = cursor;
        uint32_t label_end;
        while (end < count && bytes[end] != (uint8_t)'\n') {
            ++end;
        }
        label_end = end;
        if (label_end > cursor && bytes[label_end - 1u] == (uint8_t)'\r') {
            --label_end;
        }
        if (!utf8_valid(bytes + cursor, label_end - cursor) || entries == UINT32_MAX - 2u) {
            return 0;
        }
        if (label_end != cursor) {
            has_non_empty_label = 1;
        }
        ++entries;
        cursor = end < count ? end + 1u : count;
    }
    if (entries == 0u || !has_non_empty_label) {
        return 0;
    }
    *result = entries;
    return 1;
}

lw_status lw_rec_dictionary_load(const char* path_utf8, lw_rec_dictionary** out_dictionary,
                                 lw_error* error) {
    FILE* file;
    long length;
    lw_rec_dictionary* dictionary;
    size_t read_count;
    uint32_t start;
    uint32_t cursor;
    uint32_t entry_index = 0u;
    if (out_dictionary != NULL) {
        *out_dictionary = NULL;
    }
    if (path_utf8 == NULL || path_utf8[0] == '\0' || out_dictionary == NULL) {
        lw_set_error(error, LW_STATUS_INVALID_ARGUMENT,
                     "dictionary path and output handle are required");
        return LW_STATUS_INVALID_ARGUMENT;
    }
    file = open_read_utf8(path_utf8);
    if (file == NULL) {
        lw_set_error(error, LW_STATUS_IO_ERROR, "unable to open recognition dictionary");
        return LW_STATUS_IO_ERROR;
    }
    if (fseek(file, 0, SEEK_END) != 0 || (length = ftell(file)) < 0 ||
        fseek(file, 0, SEEK_SET) != 0 || (uint64_t)length > LW_REC_MAX_DICTIONARY_SIZE) {
        fclose(file);
        lw_set_error(error, LW_STATUS_OUT_OF_BOUNDS, "recognition dictionary size is invalid");
        return LW_STATUS_OUT_OF_BOUNDS;
    }
    dictionary = (lw_rec_dictionary*)calloc(1u, sizeof(*dictionary));
    if (dictionary == NULL) {
        fclose(file);
        lw_set_error(error, LW_STATUS_OUT_OF_MEMORY, "unable to allocate dictionary handle");
        return LW_STATUS_OUT_OF_MEMORY;
    }
    dictionary->ref_count = 1u;
    dictionary->byte_count = (uint32_t)length;
    dictionary->bytes =
        (uint8_t*)malloc(dictionary->byte_count == 0u ? 1u : dictionary->byte_count);
    if (dictionary->bytes == NULL) {
        fclose(file);
        lw_rec_dictionary_free(dictionary);
        lw_set_error(error, LW_STATUS_OUT_OF_MEMORY, "unable to allocate dictionary bytes");
        return LW_STATUS_OUT_OF_MEMORY;
    }
    read_count = fread(dictionary->bytes, 1u, dictionary->byte_count, file);
    fclose(file);
    if (read_count != dictionary->byte_count) {
        lw_rec_dictionary_free(dictionary);
        lw_set_error(error, LW_STATUS_IO_ERROR, "unable to read complete recognition dictionary");
        return LW_STATUS_IO_ERROR;
    }
    start = dictionary->byte_count >= 3u && dictionary->bytes[0] == 0xefu &&
                    dictionary->bytes[1] == 0xbbu && dictionary->bytes[2] == 0xbfu
                ? 3u
                : 0u;
    if (!count_entries(dictionary->bytes, dictionary->byte_count, start,
                       &dictionary->entry_count)) {
        lw_rec_dictionary_free(dictionary);
        lw_set_error(error, LW_STATUS_INVALID_FORMAT,
                     "recognition dictionary is empty or contains invalid UTF-8");
        return LW_STATUS_INVALID_FORMAT;
    }
    dictionary->offsets =
        (uint32_t*)malloc((size_t)dictionary->entry_count * sizeof(*dictionary->offsets));
    dictionary->lengths =
        (uint32_t*)malloc((size_t)dictionary->entry_count * sizeof(*dictionary->lengths));
    if (dictionary->offsets == NULL || dictionary->lengths == NULL) {
        lw_rec_dictionary_free(dictionary);
        lw_set_error(error, LW_STATUS_OUT_OF_MEMORY, "unable to allocate dictionary index");
        return LW_STATUS_OUT_OF_MEMORY;
    }
    cursor = start;
    while (cursor < dictionary->byte_count) {
        uint32_t end = cursor;
        uint32_t label_end;
        while (end < dictionary->byte_count && dictionary->bytes[end] != (uint8_t)'\n') {
            ++end;
        }
        label_end = end;
        if (label_end > cursor && dictionary->bytes[label_end - 1u] == (uint8_t)'\r') {
            --label_end;
        }
        dictionary->offsets[entry_index] = cursor;
        dictionary->lengths[entry_index] = label_end - cursor;
        ++entry_index;
        cursor = end < dictionary->byte_count ? end + 1u : dictionary->byte_count;
    }
    for (cursor = start; cursor < dictionary->byte_count && !dictionary->has_rtl;) {
        uint8_t codepoint_length;
        enum bidi_type type = bidi_class(
            read_codepoint(dictionary->bytes + cursor, &codepoint_length));
        dictionary->has_rtl = type == B_R || type == B_AL;
        cursor += codepoint_length;
    }
    *out_dictionary = dictionary;
    lw_set_error(error, LW_STATUS_OK, "");
    return LW_STATUS_OK;
}

void lw_rec_dictionary_free(lw_rec_dictionary* dictionary) {
    if (dictionary == NULL) {
        return;
    }
    if (dictionary->ref_count > 1u) {
        --dictionary->ref_count;
        return;
    }
    free(dictionary->lengths);
    free(dictionary->offsets);
    free(dictionary->bytes);
    free(dictionary);
}

void lw_rec_dictionary_retain(lw_rec_dictionary* dictionary) {
    if (dictionary != NULL && dictionary->ref_count != UINT32_MAX) {
        ++dictionary->ref_count;
    }
}

uint32_t lw_rec_dictionary_class_count(const lw_rec_dictionary* dictionary) {
    return dictionary == NULL ? 0u : dictionary->entry_count + 2u;
}

uint32_t lw_rec_dictionary_max_label_byte_count(const lw_rec_dictionary* dictionary) {
    uint32_t maximum = 1u;
    uint32_t index;
    if (dictionary == NULL) {
        return 0u;
    }
    for (index = 0u; index < dictionary->entry_count; ++index) {
        if (dictionary->lengths[index] > maximum) {
            maximum = dictionary->lengths[index];
        }
    }
    return maximum;
}

/* One bit per Unicode scalar makes even long lists independent of dictionary size. */
static lw_status unicode_set(const char* list, uint8_t** out) {
    const uint8_t* bytes = (const uint8_t*)list;
    size_t length;
    size_t at = 0u;
    if (list == NULL) return LW_STATUS_OK;
    length = strlen(list);
    if (length > LW_REC_MAX_DICTIONARY_SIZE ||
        !utf8_valid(bytes, (uint32_t)length)) return LW_STATUS_INVALID_ARGUMENT;
    *out = (uint8_t*)calloc(0x110000u / 8u, 1u);
    if (*out == NULL) return LW_STATUS_OUT_OF_MEMORY;
    while (at < length) {
        uint8_t size;
        uint32_t cp = read_codepoint(bytes + at, &size);
        (*out)[cp / 8u] |= (uint8_t)(1u << (cp % 8u));
        at += size;
    }
    return LW_STATUS_OK;
}

static int label_allowed(const uint8_t* label, uint32_t length,
                         const uint8_t* allow, const uint8_t* block) {
    uint32_t offset = 0u;
    while (offset < length) {
        uint8_t size;
        uint32_t cp = read_codepoint(label + offset, &size);
        unsigned bit = 1u << (cp % 8u);
        if ((allow != NULL && (allow[cp / 8u] & bit) == 0u) ||
            (block != NULL && (block[cp / 8u] & bit) != 0u)) return 0;
        offset += size;
    }
    return 1;
}

lw_status lw_rec_dictionary_filter(const lw_rec_dictionary* dictionary,
                                   const char* allowed, const char* blocked,
                                   uint8_t** out_mask, lw_error* error) {
    static const uint8_t space = ' ';
    uint8_t* allow = NULL;
    uint8_t* block = NULL;
    uint8_t* mask;
    uint32_t i;
    lw_status status;
    *out_mask = NULL;
    if (blocked != NULL && *blocked == '\0') blocked = NULL;
    if (allowed == NULL && blocked == NULL) return LW_STATUS_OK;
    status = unicode_set(allowed, &allow);
    if (status == LW_STATUS_OK) status = unicode_set(blocked, &block);
    if (status == LW_STATUS_OK) {
        mask = (uint8_t*)malloc(lw_rec_dictionary_class_count(dictionary));
        if (mask == NULL) {
            status = LW_STATUS_OUT_OF_MEMORY;
        } else {
            mask[0] = 1u; /* The CTC blank must remain an eligible separator. */
            for (i = 0u; i < dictionary->entry_count; ++i) {
                mask[i + 1u] = (uint8_t)(
                    dictionary->lengths[i] != 0u &&
                    label_allowed(dictionary->bytes + dictionary->offsets[i],
                                  dictionary->lengths[i], allow, block));
            }
            mask[dictionary->entry_count + 1u] =
                (uint8_t)label_allowed(&space, 1u, allow, block);
            *out_mask = mask;
        }
    }
    free(block);
    free(allow);
    if (status != LW_STATUS_OK)
        lw_set_error(error, status, "unable to prepare UTF-8 CTC character filter");
    return status;
}

lw_status lw_rec_filter_probabilities(float* probabilities, uint32_t steps,
                                      uint32_t classes, const uint8_t* mask) {
    uint32_t step;
    for (step = 0u; step < steps; ++step) {
        float* row = probabilities + (size_t)step * classes;
        double sum = 0.0;
        uint32_t cls;
        for (cls = 0u; cls < classes; ++cls) {
            if (mask[cls] == 0u) {
                row[cls] = 0.0f;
            } else {
                if (!isfinite(row[cls]) || row[cls] < 0.0f) return LW_STATUS_INVALID_ARGUMENT;
                sum += row[cls];
            }
        }
        if (sum == 0.0) {
            row[0] = 1.0f;
        } else {
            for (cls = 0u; cls < classes; ++cls) row[cls] = (float)(row[cls] / sum);
        }
    }
    return LW_STATUS_OK;
}

static lw_status decode_pass(const lw_rec_dictionary* dictionary, const float* probabilities,
                             uint32_t time_steps, uint32_t class_count, char* text_utf8,
                             uint64_t text_capacity, uint64_t* text_bytes, float* score,
                             uint32_t* emitted_count) {
    uint64_t bytes = 0u;
    double score_sum = 0.0;
    uint32_t emitted = 0u;
    uint32_t previous = 0u;
    uint32_t step;
    /* Greedy CTC decoding chooses the best class at each time step. Class 0 is
     * blank; consecutive repeats collapse unless a blank separates them. */
    for (step = 0u; step < time_steps; ++step) {
        const float* row = probabilities + (size_t)((uint64_t)step * class_count);
        uint32_t best_index = 0u;
        float best_value = row[0];
        uint32_t class_index;
        if (!isfinite(best_value)) {
            return LW_STATUS_INVALID_ARGUMENT;
        }
        for (class_index = 1u; class_index < class_count; ++class_index) {
            float value = row[class_index];
            if (!isfinite(value)) {
                return LW_STATUS_INVALID_ARGUMENT;
            }
            if (value > best_value) {
                best_value = value;
                best_index = class_index;
            }
        }
        if (best_index != 0u && (step == 0u || best_index != previous)) {
            const uint8_t* label;
            uint32_t label_length;
            if (best_index == dictionary->entry_count + 1u) {
                static const uint8_t space = (uint8_t)' ';
                label = &space;
                label_length = 1u;
            } else {
                uint32_t dictionary_index = best_index - 1u;
                label = dictionary->bytes + dictionary->offsets[dictionary_index];
                label_length = dictionary->lengths[dictionary_index];
            }
            if (bytes > UINT64_MAX - label_length) {
                return LW_STATUS_OUT_OF_BOUNDS;
            }
            if (text_utf8 != NULL) {
                /* Reserve one byte for the trailing NUL before touching the
                 * caller buffer.  This also keeps the known-capacity fast path
                 * safe if its internal capacity guarantee is ever violated. */
                if (bytes >= text_capacity || label_length >= text_capacity - bytes) {
                    return LW_STATUS_OUT_OF_BOUNDS;
                }
                memcpy(text_utf8 + (size_t)bytes, label, label_length);
            }
            bytes += label_length;
            score_sum += best_value;
            ++emitted;
        }
        previous = best_index;
    }
    if (text_utf8 != NULL) {
        text_utf8[(size_t)bytes] = '\0';
    }
    *text_bytes = bytes;
    *score = emitted == 0u ? 0.0f : (float)(score_sum / emitted);
    *emitted_count = emitted;
    return LW_STATUS_OK;
}

void lw_rec_ctc_emit_alignment(const lw_rec_dictionary* dictionary, const uint32_t* indices,
                               const float* scores, const float* probabilities, uint32_t steps,
                               uint32_t classes, uint32_t resized_width, uint32_t tensor_width,
                               lw_ctc_span_callback callback, void* context) {
    static const char space = ' ';
    lw_ctc_span span = {0};
    uint32_t previous = 0u;
    uint32_t step;
    for (step = 0u; step <= steps; ++step) {
        uint32_t best = 0u;
        float score = 0.0f;
        if (step < steps) {
            if (indices != NULL) {
                best = indices[step];
                score = scores[step];
            } else {
                const float* row = probabilities + (size_t)step * classes;
                uint32_t cls;
                for (cls = 1u; cls < classes; ++cls)
                    if (row[cls] > row[best]) best = cls;
                score = row[best];
            }
        }
        if (best == previous) continue;
        if (previous != 0u) {
            span.end_column = step;
            callback(context, 0u, &span, steps, resized_width, tensor_width);
        }
        if (best != 0u) {
            span.start_column = step;
            span.score = score;
            if (best == dictionary->entry_count + 1u) {
                span.text_utf8 = &space;
                span.text_bytes = 1u;
            } else {
                span.text_utf8 = (const char*)dictionary->bytes + dictionary->offsets[best - 1u];
                span.text_bytes = dictionary->lengths[best - 1u];
            }
        }
        previous = best;
    }
}

static lw_status decode_greedy_pass(const lw_rec_dictionary* dictionary,
                                    const uint32_t* best_indices,
                                    const float* best_probabilities, uint32_t time_steps,
                                    uint32_t class_count, char* text_utf8,
                                    uint64_t text_capacity, uint64_t* text_bytes, float* score,
                                    uint32_t* emitted_count) {
    uint64_t bytes = 0u;
    double score_sum = 0.0;
    uint32_t emitted = 0u;
    uint32_t previous = 0u;
    uint32_t step;
    for (step = 0u; step < time_steps; ++step) {
        uint32_t best_index = best_indices[step];
        float best_value = best_probabilities[step];
        if (best_index >= class_count || !isfinite(best_value)) {
            return LW_STATUS_INVALID_ARGUMENT;
        }
        if (best_index != 0u && (step == 0u || best_index != previous)) {
            const uint8_t* label;
            uint32_t label_length;
            if (best_index == dictionary->entry_count + 1u) {
                static const uint8_t space = (uint8_t)' ';
                label = &space;
                label_length = 1u;
            } else {
                uint32_t dictionary_index = best_index - 1u;
                label = dictionary->bytes + dictionary->offsets[dictionary_index];
                label_length = dictionary->lengths[dictionary_index];
            }
            if (bytes > UINT64_MAX - label_length) {
                return LW_STATUS_OUT_OF_BOUNDS;
            }
            if (text_utf8 != NULL) {
                if (bytes >= text_capacity || label_length >= text_capacity - bytes) {
                    return LW_STATUS_OUT_OF_BOUNDS;
                }
                memcpy(text_utf8 + (size_t)bytes, label, label_length);
            }
            bytes += label_length;
            score_sum += best_value;
            ++emitted;
        }
        previous = best_index;
    }
    if (text_utf8 != NULL) {
        text_utf8[(size_t)bytes] = '\0';
    }
    *text_bytes = bytes;
    *score = emitted == 0u ? 0.0f : (float)(score_sum / emitted);
    *emitted_count = emitted;
    return LW_STATUS_OK;
}

lw_status lw_rec_ctc_decode_f32(const lw_rec_dictionary* dictionary, const float* probabilities,
                                uint64_t probability_element_count, uint32_t time_steps,
                                uint32_t class_count, char* text_utf8, uint64_t text_capacity,
                                uint64_t* required_capacity, float* score, uint32_t* emitted_count,
                                lw_error* error) {
    uint64_t expected_elements;
    uint64_t text_bytes;
    float decoded_score;
    uint32_t decoded_count;
    lw_status status;
    if (required_capacity != NULL) {
        *required_capacity = 0u;
    }
    if (score != NULL) {
        *score = 0.0f;
    }
    if (emitted_count != NULL) {
        *emitted_count = 0u;
    }
    if (dictionary == NULL || probabilities == NULL || required_capacity == NULL || score == NULL ||
        emitted_count == NULL || time_steps == 0u || class_count == 0u ||
        (text_utf8 == NULL && text_capacity != 0u)) {
        lw_set_error(error, LW_STATUS_INVALID_ARGUMENT,
                     "dictionary, probabilities, and decode outputs are required");
        return LW_STATUS_INVALID_ARGUMENT;
    }
    expected_elements = (uint64_t)time_steps * class_count;
    if (probability_element_count != expected_elements ||
        class_count != dictionary->entry_count + 2u ||
        expected_elements > SIZE_MAX / sizeof(float)) {
        lw_set_error(error, LW_STATUS_INVALID_SHAPE,
                     "CTC probability shape or dictionary class count is invalid");
        return LW_STATUS_INVALID_SHAPE;
    }
    /* First pass computes exact UTF-8 capacity without touching caller memory. */
    status = decode_pass(dictionary, probabilities, time_steps, class_count, NULL, 0u, &text_bytes,
                         &decoded_score, &decoded_count);
    if (status != LW_STATUS_OK) {
        lw_set_error(error, status, "CTC probabilities contain invalid values");
        return status;
    }
    if (text_bytes >= SIZE_MAX) {
        lw_set_error(error, LW_STATUS_OUT_OF_BOUNDS, "CTC text capacity overflows");
        return LW_STATUS_OUT_OF_BOUNDS;
    }
    *required_capacity = text_bytes + 1u;
    *score = decoded_score;
    *emitted_count = decoded_count;
    if (text_utf8 == NULL) {
        lw_set_error(error, LW_STATUS_OK, "");
        return LW_STATUS_OK;
    }
    if (text_capacity < *required_capacity) {
        lw_set_error(error, LW_STATUS_OUT_OF_BOUNDS, "CTC text buffer is too small");
        return LW_STATUS_OUT_OF_BOUNDS;
    }
    status = decode_pass(dictionary, probabilities, time_steps, class_count, text_utf8,
                         text_capacity, &text_bytes, &decoded_score, &decoded_count);
    if (status != LW_STATUS_OK) {
        lw_set_error(error, status, "CTC decoding failed");
        return status;
    }
    lw_set_error(error, LW_STATUS_OK, "");
    return LW_STATUS_OK;
}

lw_status lw_rec_ctc_decode_known_capacity_f32(const lw_rec_dictionary* dictionary,
                                               const float* probabilities,
                                               uint64_t probability_element_count,
                                               uint32_t time_steps, uint32_t class_count,
                                               char* text_utf8, uint64_t text_capacity,
                                               uint64_t* required_capacity, float* score,
                                               uint32_t* emitted_count, lw_error* error) {
    uint64_t expected_elements;
    uint64_t text_bytes = 0u;
    float decoded_score = 0.0f;
    uint32_t decoded_count = 0u;
    lw_status status;
    if (required_capacity != NULL) {
        *required_capacity = 0u;
    }
    if (score != NULL) {
        *score = 0.0f;
    }
    if (emitted_count != NULL) {
        *emitted_count = 0u;
    }
    if (dictionary == NULL || probabilities == NULL || text_utf8 == NULL || text_capacity == 0u ||
        required_capacity == NULL || score == NULL || emitted_count == NULL || time_steps == 0u ||
        class_count == 0u) {
        lw_set_error(error, LW_STATUS_INVALID_ARGUMENT,
                     "known-capacity CTC decode inputs are required");
        return LW_STATUS_INVALID_ARGUMENT;
    }
    expected_elements = (uint64_t)time_steps * class_count;
    if (probability_element_count != expected_elements ||
        class_count != dictionary->entry_count + 2u ||
        expected_elements > SIZE_MAX / sizeof(float)) {
        lw_set_error(error, LW_STATUS_INVALID_SHAPE,
                     "CTC probability shape or dictionary class count is invalid");
        return LW_STATUS_INVALID_SHAPE;
    }
    status = decode_pass(dictionary, probabilities, time_steps, class_count, text_utf8,
                         text_capacity, &text_bytes, &decoded_score, &decoded_count);
    if (status != LW_STATUS_OK) {
        lw_set_error(error, status,
                     status == LW_STATUS_OUT_OF_BOUNDS
                         ? "CTC text buffer is too small"
                         : "CTC probabilities contain invalid values");
        return status;
    }
    if (text_bytes >= SIZE_MAX) {
        lw_set_error(error, LW_STATUS_OUT_OF_BOUNDS, "CTC text capacity overflows");
        return LW_STATUS_OUT_OF_BOUNDS;
    }
    *required_capacity = text_bytes + 1u;
    *score = decoded_score;
    *emitted_count = decoded_count;
    lw_set_error(error, LW_STATUS_OK, "");
    return LW_STATUS_OK;
}


lw_status lw_rec_ctc_decode_greedy_f32(const lw_rec_dictionary* dictionary,
                                       const uint32_t* best_indices,
                                       const float* best_probabilities, uint32_t time_steps,
                                       uint32_t class_count, char* text_utf8,
                                       uint64_t text_capacity, uint64_t* required_capacity,
                                       float* score, uint32_t* emitted_count, lw_error* error) {
    uint64_t text_bytes;
    float decoded_score;
    uint32_t decoded_count;
    lw_status status;
    if (required_capacity != NULL) {
        *required_capacity = 0u;
    }
    if (score != NULL) {
        *score = 0.0f;
    }
    if (emitted_count != NULL) {
        *emitted_count = 0u;
    }
    if (dictionary == NULL || best_indices == NULL || best_probabilities == NULL ||
        required_capacity == NULL || score == NULL || emitted_count == NULL ||
        time_steps == 0u || class_count != dictionary->entry_count + 2u ||
        (text_utf8 == NULL && text_capacity != 0u)) {
        lw_set_error(error, LW_STATUS_INVALID_ARGUMENT,
                     "dictionary, greedy classes, and decode outputs are required");
        return LW_STATUS_INVALID_ARGUMENT;
    }
    status = decode_greedy_pass(dictionary, best_indices, best_probabilities, time_steps,
                                class_count, NULL, 0u, &text_bytes, &decoded_score,
                                &decoded_count);
    if (status != LW_STATUS_OK) {
        lw_set_error(error, status, "CTC greedy outputs contain invalid values");
        return status;
    }
    if (text_bytes >= SIZE_MAX) {
        lw_set_error(error, LW_STATUS_OUT_OF_BOUNDS, "CTC text capacity overflows");
        return LW_STATUS_OUT_OF_BOUNDS;
    }
    *required_capacity = text_bytes + 1u;
    *score = decoded_score;
    *emitted_count = decoded_count;
    if (text_utf8 == NULL) {
        lw_set_error(error, LW_STATUS_OK, "");
        return LW_STATUS_OK;
    }
    if (text_capacity < *required_capacity) {
        lw_set_error(error, LW_STATUS_OUT_OF_BOUNDS, "CTC text buffer is too small");
        return LW_STATUS_OUT_OF_BOUNDS;
    }
    status = decode_greedy_pass(dictionary, best_indices, best_probabilities, time_steps,
                                class_count, text_utf8, text_capacity, &text_bytes,
                                &decoded_score, &decoded_count);
    if (status != LW_STATUS_OK) {
        lw_set_error(error, status, "CTC greedy decoding failed");
        return status;
    }
    lw_set_error(error, LW_STATUS_OK, "");
    return LW_STATUS_OK;
}

lw_status lw_rec_ctc_decode_greedy_known_capacity_f32(
    const lw_rec_dictionary* dictionary, const uint32_t* best_indices,
    const float* best_probabilities, uint32_t time_steps, uint32_t class_count,
    char* text_utf8, uint64_t text_capacity, uint64_t* required_capacity, float* score,
    uint32_t* emitted_count, lw_error* error) {
    uint64_t text_bytes = 0u;
    float decoded_score = 0.0f;
    uint32_t decoded_count = 0u;
    lw_status status;
    if (required_capacity != NULL) {
        *required_capacity = 0u;
    }
    if (score != NULL) {
        *score = 0.0f;
    }
    if (emitted_count != NULL) {
        *emitted_count = 0u;
    }
    if (dictionary == NULL || best_indices == NULL || best_probabilities == NULL ||
        text_utf8 == NULL || text_capacity == 0u || required_capacity == NULL ||
        score == NULL || emitted_count == NULL || time_steps == 0u ||
        class_count != dictionary->entry_count + 2u) {
        lw_set_error(error, LW_STATUS_INVALID_ARGUMENT,
                     "known-capacity CTC greedy decode inputs are required");
        return LW_STATUS_INVALID_ARGUMENT;
    }
    status = decode_greedy_pass(dictionary, best_indices, best_probabilities, time_steps,
                                class_count, text_utf8, text_capacity, &text_bytes,
                                &decoded_score, &decoded_count);
    if (status != LW_STATUS_OK) {
        lw_set_error(error, status,
                     status == LW_STATUS_OUT_OF_BOUNDS
                         ? "CTC text buffer is too small"
                         : "CTC greedy outputs contain invalid values");
        return status;
    }
    if (text_bytes >= SIZE_MAX) {
        lw_set_error(error, LW_STATUS_OUT_OF_BOUNDS, "CTC text capacity overflows");
        return LW_STATUS_OUT_OF_BOUNDS;
    }
    *required_capacity = text_bytes + 1u;
    *score = decoded_score;
    *emitted_count = decoded_count;
    lw_set_error(error, LW_STATUS_OK, "");
    return LW_STATUS_OK;
}
