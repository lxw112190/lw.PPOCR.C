#include "server_internal.h"
#include "httplib.h"

extern "C" {
#include "cpu_features.h"
}

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <locale>
#include <map>
#include <sstream>
#include <thread>
#include <tuple>
#include <utility>

#if defined(_WIN32)
#include <windows.h>
#include <psapi.h>
#else
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/utsname.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <mach/mach.h>
#include <sys/sysctl.h>
#endif
#endif

namespace lw_http {
namespace {

using Clock = std::chrono::steady_clock;
char AsciiLower(char ch) {
    return ch >= 'A' && ch <= 'Z' ? static_cast<char>(ch + ('a' - 'A')) : ch;
}
struct AsciiCaseLess {
    bool operator()(const std::string& left, const std::string& right) const {
        return std::lexicographical_compare(left.begin(), left.end(), right.begin(), right.end(),
            [](char a, char b) { return AsciiLower(a) < AsciiLower(b); });
    }
};
using Fields = std::map<std::string, std::string, AsciiCaseLess>;
using Point = lw_polygon_point;
using Polygon = std::vector<Point>;

double Elapsed(Clock::time_point started) {
    return std::chrono::duration<double, std::milli>(Clock::now() - started).count();
}

std::ostringstream Json() {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::setprecision(9);
    return out;
}

std::string Quote(const std::string& value) { return "\"" + JsonEscape(value) + "\""; }

std::string RequestId(const httplib::Request& request) {
    const auto id = request.get_header_value("X-Request-Id");
    if (id.empty() || id.size() > 256) return MakeRequestId();
    for (unsigned char ch : id)
        if (ch < 0x20u || ch > 0x7eu) return MakeRequestId();
    return id;
}

void Problem(httplib::Response& response, const std::string& id, const ApiError& error) {
    auto json = Json();
    json << "{\"type\":\"https://github.com/lxw112190/lw.PPOCR.C/blob/main/docs/http-api.md#errors\","
         << "\"title\":" << Quote(httplib::status_message(error.status()))
         << ",\"status\":" << error.status() << ",\"detail\":" << Quote(error.what())
         << ",\"code\":" << Quote(error.code()) << ",\"traceId\":" << Quote(id);
    if (!error.field().empty())
        json << ",\"errors\":{" << Quote(error.field()) << ":[" << Quote(error.what()) << "]}";
    response.status = error.status();
    SetCommonHeaders(response, id);
    response.set_content(json.str() + "}", "application/problem+json");
}

void Invalid(const std::string& field, const std::string& message) {
    throw ApiError(400, "invalid_argument", message, field);
}

std::string Environment(const char* name) {
#if defined(_WIN32)
    char* raw = nullptr;
    size_t length = 0;
    if (_dupenv_s(&raw, &length, name) != 0) return {};
    std::unique_ptr<char, decltype(&std::free)> value(raw, std::free);
    return value ? std::string(value.get()) : std::string();
#else
    const char* value = std::getenv(name);
    return value == nullptr ? std::string() : std::string(value);
#endif
}

uint64_t EnvironmentLimit(const char* name, uint64_t fallback, uint64_t maximum, bool allow_zero = false) {
    const auto value = Environment(name);
    if (value.empty()) return fallback;
    if (value.find_first_not_of("0123456789") == std::string::npos) {
        const auto limit = std::stoull(value);
        if (limit <= maximum && (limit != 0 || allow_zero)) return limit;
    }
    throw std::runtime_error(std::string("Invalid ") + name + ".");
}

bool KeyMatches(const httplib::Request& request, const std::string& key) {
    if (key.empty()) return true;
    const auto direct = request.get_header_value("X-API-Key");
    const auto auth = request.get_header_value("Authorization");
    const auto equals = [](const std::string& a, const std::string& b) {
        if (a.size() != b.size()) return false;
        unsigned difference = 0;
        for (size_t i = 0; i < a.size(); ++i)
            difference |= static_cast<unsigned char>(a[i]) ^ static_cast<unsigned char>(b[i]);
        return difference == 0;
    };
    return equals(direct, key) || equals(auth, "Bearer " + key);
}

struct Language {
    const char* id;
    const char* name;
    const char* native_name;
};
const Language kLanguages[] = {
    {"zh", "Chinese", "中文"}, {"en", "English", "English"}, {"latin", "Latin", "Latin"},
    {"korean", "Korean", "한국어"}, {"eslav", "East Slavic", "Восточнославянские"},
    {"cyrillic", "Cyrillic", "Кириллица"}, {"arabic", "Arabic", "العربية"},
    {"th", "Thai", "ไทย"}, {"el", "Greek", "Ελληνικά"}, {"devanagari", "Devanagari", "देवनागरी"},
    {"ta", "Tamil", "தமிழ்"}, {"te", "Telugu", "తెలుగు"}
};
const char* const kVariants[] = {"tiny", "small", "medium"};
const char* const kExtensions[] = {"orientation", "layout", "table", "seal", "unwarp"};
const char* const kPostRoutes[] = {
    "ocr", "document", "layout", "table", "seal", "unwarp", "orientation", "detect", "classify", "recognize"
};
const char* const kLayoutLabels[] = {
    "abstract", "algorithm", "aside_text", "chart", "content", "display_formula", "doc_title",
    "figure_title", "footer", "footer_image", "footnote", "formula_number", "header", "header_image",
    "image", "inline_formula", "number", "paragraph_title", "reference", "reference_content",
    "seal", "table", "text", "vertical_text", "vision_footnote"
};

template <size_t N>
bool Includes(const char* const (&values)[N], const std::string& value) {
    return std::find(values, values + N, value) != values + N;
}

bool IsLanguage(const std::string& id) {
    for (const auto& language : kLanguages)
        if (id == language.id) return true;
    return false;
}

std::string Value(const Fields& fields, const std::string& name, const std::string& fallback = {}) {
    const auto field = fields.find(name);
    return field == fields.end() || field->second.empty() ? fallback : field->second;
}

std::string Normalize(std::string value) {
    const auto begin = value.find_first_not_of(" \t\r\n");
    if (begin == std::string::npos) return {};
    value = value.substr(begin, value.find_last_not_of(" \t\r\n") - begin + 1);
    for (char& ch : value) ch = AsciiLower(ch);
    return value;
}

bool Boolean(const Fields& fields, const std::string& name, bool fallback = false) {
    const auto value = Normalize(Value(fields, name, fallback ? "true" : "false"));
    if (value == "true" || value == "1") return true;
    if (value == "false" || value == "0") return false;
    Invalid(name, "Must be true, false, 1, or 0.");
    return false;
}

bool ValidUtf8(const std::string& s) {
    size_t i = 0, utf16_units = 0;
    while (i < s.size()) {
        if (++utf16_units > 20000) return false;
        const auto head = static_cast<uint8_t>(s[i++]);
        if (head == 0) return false;
        if (head < 0x80) continue;
        const size_t count = head >= 0xc2 && head <= 0xdf ? 1 :
            (head >= 0xe0 && head <= 0xef ? 2 : (head >= 0xf0 && head <= 0xf4 ? 3 : 0));
        if (!count || count > s.size() - i) return false;
        if (count == 3 && ++utf16_units > 20000) return false;
        const auto next = static_cast<uint8_t>(s[i]);
        if ((head == 0xe0 && next < 0xa0) || (head == 0xed && next >= 0xa0) ||
            (head == 0xf0 && next < 0x90) || (head == 0xf4 && next >= 0x90)) return false;
        for (size_t n = 0; n < count; ++n)
            if ((static_cast<uint8_t>(s[i++]) & 0xc0) != 0x80) return false;
    }
    return true;
}

struct Options {
    std::string model;
    std::string language;
    std::string allowed;
    std::string blocked;
    std::string format;
    bool has_allow = false;
    bool characters = false;
    bool orientation = false;
    bool unwarp = false;
    bool return_image = false;
    bool tables = true;
    bool seals = true;

    bool filtered() const { return has_allow || !blocked.empty(); }
    const char* allow() const { return has_allow ? allowed.c_str() : nullptr; }
    const char* block() const { return blocked.empty() ? nullptr : blocked.c_str(); }
};

Options ParseOptions(const std::string& route, const Fields& fields, const std::string& model,
                     const std::string& language, bool orientation) {
    const bool page = route == "ocr" || route == "document";
    const bool language_option = page || route == "recognize";
    const bool model_option = language_option || route == "detect" || route == "table" || route == "seal";
    const bool chars = route == "ocr" || route == "recognize";
    for (const auto& field : fields) {
        std::string key = field.first;
        for (char& ch : key) ch = AsciiLower(ch);
        if ((model_option && key == "model") || (language_option && key == "language") ||
            (chars && (key == "characters" || key == "characterpreset" || key == "allowedcharacters" ||
                       key == "blockedcharacters")) ||
            (page && (key == "orientation" || key == "unwarp" || key == "returnimage")) ||
            (route == "document" && (key == "tables" || key == "seals")) ||
            (route == "unwarp" && key == "format")) continue;
        Invalid(field.first, "Unknown field.");
    }
    Options options;
    options.model = model_option ? Normalize(Value(fields, "model", model)) : model;
    options.language = language_option ? Normalize(Value(fields, "language", language)) : "zh";
    if (options.language == "ch") options.language = "zh";
    if (!Includes(kVariants, options.model)) Invalid("model", "Must be one of tiny, small, medium.");
    if (!IsLanguage(options.language)) Invalid("language", "Unknown recognition language.");
    options.characters = Boolean(fields, "characters");
    options.orientation = page && Boolean(fields, "orientation", orientation);
    options.unwarp = page && Boolean(fields, "unwarp");
    options.return_image = page && Boolean(fields, "returnImage");
    options.tables = Boolean(fields, "tables", true);
    options.seals = Boolean(fields, "seals", true);
    options.format = Normalize(Value(fields, "format", "png"));
    if (options.format == "jpg") options.format = "jpeg";
    if (options.format != "png" && options.format != "jpeg" && options.format != "json")
        Invalid("format", "Must be one of png, jpeg, json.");
    options.allowed = Value(fields, "allowedCharacters");
    options.has_allow = !options.allowed.empty();
    options.blocked = Value(fields, "blockedCharacters");
    const auto preset = Normalize(Value(fields, "characterPreset", "none"));
    if (preset != "none") {
        if (options.has_allow) Invalid("allowedCharacters", "Cannot be combined with characterPreset.");
        options.has_allow = true;
        if (preset == "digits") options.allowed = "0123456789";
        else if (preset == "ascii") {
            for (char ch = ' '; ch <= '~'; ++ch) options.allowed += ch;
        } else Invalid("characterPreset", "Must be one of digits, ascii.");
    }
    if (!ValidUtf8(options.allowed))
        Invalid("allowedCharacters", "Must be valid Unicode with at most 20000 UTF-16 code units.");
    if (!ValidUtf8(options.blocked))
        Invalid("blockedCharacters", "Must be valid Unicode with at most 20000 UTF-16 code units.");
    return options;
}

struct Upload {
    Fields fields;
    const std::string* bytes;
};

Upload ParseUpload(const httplib::Request& request) {
    Upload upload{{}, &request.body};
    for (const auto& entry : request.params)
        if (!upload.fields.emplace(entry).second) Invalid(entry.first, "Field cannot be repeated.");
    const auto media = LowerMediaType(request.get_header_value("Content-Type"));
    if (media == "multipart/form-data") {
        const auto file = std::find_if(request.form.files.begin(), request.form.files.end(),
            [](const httplib::FormFiles::value_type& entry) { return Normalize(entry.first) == "file"; });
        if (file == request.form.files.end()) Invalid("file", "A file upload is required.");
        if (request.form.files.size() != 1) Invalid("file", "Send exactly one file.");
        upload.bytes = &file->second.content;
        for (const auto& entry : request.form.fields)
            if (!upload.fields.emplace(entry.first, entry.second.content).second)
                Invalid(entry.first, "Field cannot be repeated.");
    } else if (media.compare(0, 6, "image/") != 0 && media != "application/octet-stream") {
        throw ApiError(415, "unsupported_media_type", "Send a raw image or a multipart file.");
    }
    if (upload.bytes->empty()) Invalid("file", "The image is empty.");
    return upload;
}

Polygon Quad(const lw_detection_box& box) {
    return {{box.x1, box.y1}, {box.x2, box.y2}, {box.x3, box.y3}, {box.x4, box.y4}};
}

Polygon Quad(const float* box) {
    return {{box[0], box[1]}, {box[2], box[3]}, {box[4], box[5]}, {box[6], box[7]}};
}

void Geometry(std::ostream& json, const Polygon& polygon, bool integer_bounds = false) {
    float left = polygon.front().x, top = polygon.front().y, right = left, bottom = top;
    const auto round = [](float v) { return std::nearbyint(static_cast<double>(v * 10.0f)) / 10.0; };
    json << ",\"polygon\":[";
    for (size_t i = 0; i < polygon.size(); ++i) {
        const auto& p = polygon[i];
        left = std::min(left, p.x);
        right = std::max(right, p.x);
        top = std::min(top, p.y);
        bottom = std::max(bottom, p.y);
        if (i) json << ',';
        json << '[' << round(p.x) << ',' << round(p.y) << ']';
    }
    const auto edge = [integer_bounds, round](float v) {
        return integer_bounds ? std::trunc(static_cast<double>(v)) : round(v);
    };
    json << "],\"bbox\":[" << edge(left) << ',' << edge(top) << ','
         << edge(right) << ',' << edge(bottom) << ']';
}

std::string LinesText(const OcrOutput& output) {
    std::string text;
    for (const auto& line : output.lines) {
        if (!line.text_length) continue;
        if (!text.empty()) text += '\n';
        text.append(output.text, static_cast<size_t>(line.text_offset), static_cast<size_t>(line.text_length));
    }
    return text;
}

struct Span {
    std::string text;
    lw_ctc_span ctc;
};

struct Alignment {
    std::vector<Span> spans;
    uint32_t steps = 0;
    uint32_t resized = 0;
    uint32_t tensor = 0;
};

struct Alignments {
    explicit Alignments(size_t max_lines) : lines(max_lines) {}
    std::vector<Alignment> lines;
    std::atomic<bool> failed{false};
};

void CaptureSpan(void* context, uint32_t line, const lw_ctc_span* span, uint32_t steps,
                 uint32_t resized, uint32_t tensor) {
    auto& capture = *static_cast<Alignments*>(context);
    if (line >= capture.lines.size()) { capture.failed = true; return; }
    auto& alignment = capture.lines[line];
    try {
        alignment.spans.push_back({std::string(span->text_utf8, span->text_bytes),
                                   {nullptr, span->text_bytes, span->start_column,
                                    span->end_column, span->score}});
        alignment.steps = steps;
        alignment.resized = resized;
        alignment.tensor = tensor;
    } catch (...) {
        capture.failed = true;
    }
}

struct Rotation {
    uint32_t degrees = 0;
    float score = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    bool applied = false;

    Polygon ToSource(Polygon points) const {
        for (auto& p : points) {
            const float x = p.x, y = p.y;
            if (degrees == 90) { p.x = static_cast<float>(width - 1) - y; p.y = x; }
            else if (degrees == 180) {
                p.x = static_cast<float>(width - 1) - x;
                p.y = static_cast<float>(height - 1) - y;
            } else if (degrees == 270) { p.x = y; p.y = static_cast<float>(height - 1) - x; }
        }
        return points;
    }
};

BgrImage DeskewRotation(const BgrImage& input, const Rotation& rotation) {
    const bool turned = rotation.degrees == 90 || rotation.degrees == 270;
    BgrImage output;
    output.width = turned ? input.height : input.width;
    output.height = turned ? input.width : input.height;
    output.pixels.resize(input.pixels.size());
    for (uint32_t y = 0; y < output.height; ++y) {
        for (uint32_t x = 0; x < output.width; ++x) {
            uint32_t sx = x, sy = y;
            if (rotation.degrees == 90) { sx = input.width - 1 - y; sy = x; }
            else if (rotation.degrees == 180) { sx = input.width - 1 - x; sy = input.height - 1 - y; }
            else if (rotation.degrees == 270) { sx = y; sy = input.height - 1 - x; }
            std::copy_n(input.pixels.data() + (static_cast<size_t>(sy) * input.width + sx) * 3, 3,
                        output.pixels.data() + (static_cast<size_t>(y) * output.width + x) * 3);
        }
    }
    return output;
}

void Characters(std::ostream& json, const Alignment& alignment, const lw_detection_box& box,
                uint32_t rotation_degrees, const Rotation& rotation) {
    const auto& spans = alignment.spans;
    json << ",\"characters\":[";
    for (size_t i = 0; i < spans.size(); ++i) {
        const auto& span = spans[i];
        lw_polygon_point corners[4];
        if (lw_ctc_estimate_character_box(&box, rotation_degrees, &span.ctc,
                i ? &spans[i - 1].ctc : nullptr, i + 1 < spans.size() ? &spans[i + 1].ctc : nullptr,
                alignment.steps, alignment.resized, alignment.tensor, corners) != LW_STATUS_OK) {
            throw std::runtime_error("Invalid CTC character geometry.");
        }
        if (i) json << ',';
        json << "{\"text\":" << Quote(span.text) << ",\"score\":" << span.ctc.score;
        Geometry(json, rotation.ToSource(Polygon(corners, corners + 4)));
        json << '}';
    }
    json << ']';
}

void OcrLines(std::ostream& json, const OcrOutput& output, const Rotation& rotation,
              const Alignments* alignments = nullptr, bool region = false) {
    json << "\"lines\":[";
    bool first = true;
    for (size_t i = 0; i < output.lines.size(); ++i) {
        const auto& line = output.lines[i];
        if (!line.text_length && !region) continue;
        if (!first) json << ',';
        first = false;
        const auto quad = Quad(line.box);
        json << "{\"text\":" << Quote(output.text.substr(static_cast<size_t>(line.text_offset),
                static_cast<size_t>(line.text_length))) << ",\"score\":" << line.recognition_score;
        if (!region) json << ",\"detectionScore\":" << line.box.score << ",\"angle\":" << line.applied_rotation_degrees
                          << ",\"angleScore\":" << line.classification_score;
        Geometry(json, rotation.ToSource(quad));
        if (alignments) Characters(json, alignments->lines[i], line.box, line.applied_rotation_degrees, rotation);
        json << '}';
    }
    json << ']';
}

void Check(lw_status status, const lw_error* error = nullptr) {
    if (status == LW_STATUS_OK) return;
    throw std::runtime_error(std::string(lw_status_string(status)) +
        (error == nullptr ? "" : std::string(": ") + error->message));
}

uint64_t FileBytes(const std::string& path) {
#if defined(_WIN32)
    const int length = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path.c_str(), -1, nullptr, 0);
    if (length <= 0) return 0;
    std::vector<wchar_t> wide(static_cast<size_t>(length));
    if (!MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path.c_str(), -1, wide.data(), length)) return 0;
    WIN32_FILE_ATTRIBUTE_DATA data{};
    if (!GetFileAttributesExW(wide.data(), GetFileExInfoStandard, &data) ||
        (data.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0) return 0;
    return (static_cast<uint64_t>(data.nFileSizeHigh) << 32) | data.nFileSizeLow;
#else
    struct stat data{};
    return stat(path.c_str(), &data) == 0 && S_ISREG(data.st_mode) && data.st_size > 0
        ? static_cast<uint64_t>(data.st_size) : 0;
#endif
}

template <typename T> using Handle = std::unique_ptr<T, void (*)(T*)>;

struct ModelPaths {
    std::string det;
    std::string cls;
    std::string rec;
    std::string dictionary;
};

struct ModelState {
    explicit ModelState(uint64_t bytes) : size(bytes) {}
    std::atomic<const char*> status{"unloaded"};
    uint64_t size;
    std::atomic<double> load_ms{0};
};

struct Timings {
    Clock::time_point start = Clock::now();
    double queue = 0, decode = 0, inference = 0, orientation = 0, unwarp = 0, layout = 0;

    void Write(std::ostream& json, httplib::Response& response) const {
        const double total = Elapsed(start);
        auto server = Json();
        server << "queue;dur=" << queue << ", decode;dur=" << decode
               << ", inference;dur=" << inference << ", total;dur=" << total;
        json << ",\"timings\":{\"queueMs\":" << queue << ",\"decodeMs\":" << decode
             << ",\"inferenceMs\":" << inference << ",\"totalMs\":" << total;
        if (orientation > 0) { json << ",\"orientationMs\":" << orientation; server << ", orientation;dur=" << orientation; }
        if (unwarp > 0) { json << ",\"unwarpMs\":" << unwarp; server << ", unwarp;dur=" << unwarp; }
        if (layout > 0) { json << ",\"layoutMs\":" << layout; server << ", layout;dur=" << layout; }
        json << '}';
        response.set_header("Server-Timing", server.str());
    }
};

std::string Base64(const std::string& bytes) {
    static const char alphabet[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve((bytes.size() + 2) / 3 * 4);
    for (size_t i = 0; i < bytes.size(); i += 3) {
        const size_t remain = bytes.size() - i;
        const uint32_t value = (static_cast<uint32_t>(static_cast<uint8_t>(bytes[i])) << 16) |
            (remain > 1 ? static_cast<uint32_t>(static_cast<uint8_t>(bytes[i + 1])) << 8 : 0) |
            (remain > 2 ? static_cast<uint8_t>(bytes[i + 2]) : 0);
        out += alphabet[value >> 18];
        out += alphabet[(value >> 12) & 63];
        out += remain > 1 ? alphabet[(value >> 6) & 63] : '=';
        out += remain > 2 ? alphabet[value & 63] : '=';
    }
    return out;
}

void ImageJson(std::ostream& json, const BgrImage& image) {
    json << "{\"contentType\":\"image/jpeg\",\"width\":" << image.width
         << ",\"height\":" << image.height << ",\"data\":\"" << Base64(EncodeUpload(image, false)) << "\"}";
}

void PageJson(std::ostream& json, uint32_t width, uint32_t height, bool unwarped,
              const Rotation& rotation, const BgrImage* image = nullptr) {
    json << ",\"page\":{\"width\":" << width << ",\"height\":" << height
         << ",\"coordinateSpace\":\"" << (unwarped ? "unwarped" : "source")
         << "\",\"unwarped\":" << (unwarped ? "true" : "false");
    if (rotation.applied) json << ",\"orientation\":{\"degrees\":" << rotation.degrees
                               << ",\"score\":" << rotation.score << '}';
    if (image) { json << ",\"image\":"; ImageJson(json, *image); }
    json << '}';
}

class ApiV1 {
public:
    ApiV1(const Config& config, OcrEngine& legacy);
    ~ApiV1() { if (preload_worker_.joinable()) preload_worker_.join(); }

    void Dispatch(const httplib::Request& request, httplib::Response& response,
                  const std::string& route);
    void Preload();

private:
    std::string Extension(const std::string& directory, const std::string& file = "inference.onnx") const;
    ModelPaths Paths(const Options& options) const;
    void WriteState(std::ostream& json, const std::string& id) const;
    void WriteModels(std::ostream& json) const;
    void WriteSystem(std::ostream& json);
    void LoadModel(const std::string& id);
    OcrEngine& Ocr(const Options& options);
    lw_recognizer* Recognizer(const Options& options);
    lw_detector* Detector(const std::string& variant);
    lw_classifier* Classifier();
    lw_document_orientation* Orientation();
    lw_document_unwarper* Unwarper();
    lw_document_layout* Layout();
    lw_table_structure* Table();
    lw_document_orientation* TableClassifier();
    lw_detector* SealDetector();

    void Infer(const httplib::Request& request, httplib::Response& response,
               const std::string& route, const std::string& id);
    Rotation ReadOrientation(const BgrImage& image);
    void Unwarp(BgrImage& image);
    void DetectJson(std::ostream& json, const BgrImage& image, const Options& options);
    void RecognizeJson(std::ostream& json, const BgrImage& image, const Options& options);
    void LayoutJson(std::ostream& json, const BgrImage& image, const Options& options,
                    const Rotation& rotation, bool document, Timings& timings);
    std::pair<std::string, std::string> TableJson(std::ostream& json, const BgrImage& image,
                                                const Options& options, bool region = false);
    std::string SealLines(std::ostream& json, const BgrImage& image, const Options& options);

    void Enter(const httplib::Request* request = nullptr);
    void Leave(bool fault);
    template <typename Load> void Track(const std::string& id, Load load);

    Config config_;
    OcrEngine& legacy_;
    const std::string api_key_ = Environment("OCR__ApiKey");
    const Clock::time_point started_ = Clock::now();
    const std::time_t started_wall_ = std::time(nullptr);
    std::string default_model_ = "tiny";
    std::string default_language_ = "zh";
    bool default_orientation_ = false;
    const uint64_t max_upload_ = EnvironmentLimit("OCR__MaxUploadBytes",
        std::min<uint64_t>(20u * 1024u * 1024u, kMaxUploadBytes), kMaxUploadBytes);
    const uint64_t max_pixels_ = EnvironmentLimit("OCR__MaxImagePixels", kMaxImagePixels, kMaxImagePixels);
    std::map<std::string, ModelState> models_;
    std::map<std::string, std::unique_ptr<OcrEngine>> ocr_;
    std::map<std::string, Handle<lw_recognizer>> recognizers_;
    std::map<std::string, Handle<lw_detector>> detectors_;
    std::unique_ptr<OcrEngine> custom_ocr_;
    std::string custom_ocr_key_;
    Handle<lw_classifier> classifier_{nullptr, lw_classifier_free};
    Handle<lw_document_orientation> orientation_{nullptr, lw_document_orientation_free};
    Handle<lw_document_unwarper> unwarp_{nullptr, lw_document_unwarper_free};
    Handle<lw_document_layout> layout_{nullptr, lw_document_layout_free};
    Handle<lw_table_structure> table_{nullptr, lw_table_structure_free};
    Handle<lw_document_orientation> table_classifier_{nullptr, lw_document_orientation_free};
    Handle<lw_detector> seal_{nullptr, lw_detector_free};
    std::atomic<bool> ready_{true};
    std::mutex queue_mutex_;
    std::condition_variable queue_changed_;
    bool active_ = false;
    unsigned queued_ = 0;
    unsigned max_queue_ = LW_HTTP_THREAD_POOL_COUNT > 2 ? LW_HTTP_THREAD_POOL_COUNT - 2 : 0;
    uint64_t completed_ = 0, rejected_ = 0, canceled_ = 0, faulted_ = 0;
    std::array<double, 100> recent_ms_{};
    double completed_ms_ = 0;
    Clock::time_point active_start_;
    std::thread preload_worker_;
};

ApiV1::ApiV1(const Config& config, OcrEngine& legacy) : config_(config), legacy_(legacy) {
    const auto model = Normalize(Environment("OCR__DefaultModel"));
    auto language = Normalize(Environment("OCR__DefaultLanguage"));
    if (language == "ch") language = "zh";
    const auto orientation = Environment("OCR__DefaultOrientation");
    const auto max_queue = Environment("OCR__MaxQueue");
    if (!model.empty()) {
        if (!Includes(kVariants, model)) throw std::runtime_error("Invalid OCR__DefaultModel.");
        default_model_ = model;
    }
    if (!language.empty()) {
        if (!IsLanguage(language)) throw std::runtime_error("Invalid OCR__DefaultLanguage.");
        default_language_ = language;
    }
    if (!orientation.empty()) default_orientation_ = Boolean({{"orientation", orientation}}, "orientation");
    if (!max_queue.empty())
        max_queue_ = static_cast<unsigned>(EnvironmentLimit("OCR__MaxQueue", max_queue_, max_queue_, true));
    for (const auto* variant : kVariants) {
        Options options;
        options.model = variant;
        options.language = "zh";
        const auto paths = Paths(options);
        const auto det = FileBytes(paths.det), cls = FileBytes(paths.cls);
        const auto rec = FileBytes(paths.rec), dict = FileBytes(paths.dictionary);
        const uint64_t bytes = det && rec && dict && (cls || !config_.use_classifier)
            ? det + cls + rec + dict : 0;
        models_.emplace(std::piecewise_construct, std::forward_as_tuple(variant), std::forward_as_tuple(bytes));
    }
    for (const auto& lang : kLanguages) {
        if (std::string(lang.id) == "zh") continue;
        Options options;
        options.model = "tiny";
        options.language = lang.id;
        const auto paths = Paths(options);
        const auto rec = FileBytes(paths.rec), dict = FileBytes(paths.dictionary);
        const uint64_t bytes = rec && dict ? rec + dict : 0;
        models_.emplace(std::piecewise_construct, std::forward_as_tuple(lang.id), std::forward_as_tuple(bytes));
    }
    const auto table_classifier = FileBytes(Extension("PP-LCNet_x1_0_table_cls"));
    const auto table_structure = FileBytes(Extension("SLANet_plus"));
    const std::pair<const char*, uint64_t> extensions[] = {
        {"orientation", FileBytes(Extension("doc_ori", "PP-LCNet_x1_0_doc_ori.onnx"))},
        {"layout", FileBytes(Extension("PP-DocLayoutV4"))},
        {"table", table_classifier && table_structure ? table_classifier + table_structure : 0},
        {"seal", FileBytes(Extension("PP-OCRv4_mobile_seal_det"))},
        {"unwarp", FileBytes(Extension("UVDoc"))}
    };
    for (const auto& item : extensions)
        models_.emplace(std::piecewise_construct, std::forward_as_tuple(item.first), std::forward_as_tuple(item.second));
    models_.at("tiny").status = "loaded";
}

std::string ApiV1::Extension(const std::string& directory, const std::string& file) const {
    return JoinPath(JoinPath(JoinPath(config_.model_root, "extensions"), directory), file);
}

ModelPaths ApiV1::Paths(const Options& options) const {
    auto variant = JoinPath(config_.model_root, "ppocrv6-" + options.model);
    if (options.model == "tiny" && FileBytes(ModelPath(config_.models, "det"))) variant = config_.models;
    auto dict = JoinPath(variant, "ppocr_keys.txt");
    if (options.model != "tiny" && !FileBytes(dict))
        dict = JoinPath(JoinPath(config_.model_root, "ppocrv6-shared"), "PP-OCRv6_small_rec_dict.txt");
    ModelPaths paths{ModelPath(variant, "det"), ModelPath(config_.models, "cls"), ModelPath(variant, "rec"), dict};
    if (options.language != "zh") {
        const auto name = options.language + "_PP-OCRv5_mobile_rec";
        paths.rec = Extension(name);
        paths.dictionary = Extension(name, "dict.txt");
    }
    return paths;
}

template <typename Load> void ApiV1::Track(const std::string& id, Load load) {
    auto& state = models_.at(id);
    const auto started = Clock::now();
    state.status = "loading";
    try {
        load();
        state.load_ms = Elapsed(started);
        state.status = "loaded";
    } catch (...) {
        state.status = "failed";
        throw;
    }
}

OcrEngine& ApiV1::Ocr(const Options& options) {
    if (options.language == "zh" && options.model == "tiny") return legacy_;
    const auto paths = Paths(options);
    const auto create = [&]() {
        return std::unique_ptr<OcrEngine>(new OcrEngine(config_, paths.det, paths.cls, paths.rec,
                                                       paths.dictionary));
    };
    if (options.language == "zh") {
        auto& model = ocr_[options.model];
        if (!model) Track(options.model, [&] { model = create(); });
        return *model;
    }
    const auto key = options.model + '\n' + options.language;
    if (custom_ocr_key_ != key || !custom_ocr_) {
        custom_ocr_.reset();
        custom_ocr_ = create();
        custom_ocr_key_ = key;
    }
    return *custom_ocr_;
}

lw_recognizer* ApiV1::Recognizer(const Options& options) {
    const auto paths = Paths(options);
    const auto create = [&]() {
        lw_recognizer* result = nullptr;
        lw_recognizer_options settings;
        lw_recognizer_options_init(&settings);
        settings.target_width = config_.rec_max_width;
        lw_error error;
        lw_error_init(&error);
        const auto status = lw_recognizer_create(paths.rec.c_str(), paths.dictionary.c_str(),
            &settings, &result, &error);
        Handle<lw_recognizer> handle(result, lw_recognizer_free);
        Check(status, &error);
        return handle;
    };
    const auto id = options.language == "zh" ? options.model : options.language;
    const auto found = recognizers_.find(id);
    if (found != recognizers_.end()) return found->second.get();
    if (options.language == "zh") {
        const auto insert = recognizers_.emplace(id, create());
        return insert.first->second.get();
    }
    Track(id, [&] { recognizers_.emplace(id, create()); });
    return recognizers_.at(id).get();
}

lw_detector* ApiV1::Detector(const std::string& variant) {
    const auto found = detectors_.find(variant);
    if (found != detectors_.end()) return found->second.get();
    Options options;
    options.model = variant;
    options.language = "zh";
    lw_error error;
    lw_error_init(&error);
    lw_detector* result = nullptr;
    const auto status = lw_detector_create(Paths(options).det.c_str(), nullptr, &result, &error);
    Handle<lw_detector> handle(result, lw_detector_free);
    Check(status, &error);
    return detectors_.emplace(variant, std::move(handle)).first->second.get();
}

lw_classifier* ApiV1::Classifier() {
    if (!classifier_) {
        lw_error error;
        lw_error_init(&error);
        lw_classifier* result = nullptr;
        const auto status = lw_classifier_create(ModelPath(config_.models, "cls").c_str(), nullptr, &result, &error);
        classifier_.reset(result);
        Check(status, &error);
    }
    return classifier_.get();
}

template <typename T, typename Create>
void LoadExtension(Handle<T>& target, const std::string& path, Create create) {
    lw_error error;
    lw_error_init(&error);
    T* result = nullptr;
    const auto status = create(path.c_str(), &result, &error);
    target.reset(result);
    Check(status, &error);
}

lw_document_orientation* ApiV1::Orientation() {
    if (!orientation_) Track("orientation", [&] {
        LoadExtension(orientation_, Extension("doc_ori", "PP-LCNet_x1_0_doc_ori.onnx"),
                      lw_document_orientation_create);
    });
    return orientation_.get();
}

lw_document_unwarper* ApiV1::Unwarper() {
    if (!unwarp_) Track("unwarp", [&] { LoadExtension(unwarp_, Extension("UVDoc"), lw_document_unwarper_create); });
    return unwarp_.get();
}

lw_document_layout* ApiV1::Layout() {
    if (!layout_) Track("layout", [&] {
        LoadExtension(layout_, Extension("PP-DocLayoutV4"),
            [](const char* path, lw_document_layout** out, lw_error* error) {
                return lw_document_layout_v4_create(path, nullptr, out, error);
            });
    });
    return layout_.get();
}

lw_table_structure* ApiV1::Table() {
    if (!table_) Track("table", [&] {
        LoadExtension(table_classifier_, Extension("PP-LCNet_x1_0_table_cls"), lw_table_classifier_create);
        LoadExtension(table_, Extension("SLANet_plus"),
            [](const char* path, lw_table_structure** out, lw_error* error) {
                return lw_table_structure_create_onnx(path, 488, 488, out, error);
            });
    });
    return table_.get();
}

lw_document_orientation* ApiV1::TableClassifier() {
    Table();
    return table_classifier_.get();
}

lw_detector* ApiV1::SealDetector() {
    if (!seal_) Track("seal", [&] {
        LoadExtension(seal_, Extension("PP-OCRv4_mobile_seal_det"), lw_seal_detector_create);
    });
    return seal_.get();
}

Rotation ApiV1::ReadOrientation(const BgrImage& image) {
    Rotation rotation;
    rotation.applied = true;
    rotation.width = image.width;
    rotation.height = image.height;
    lw_error error;
    lw_error_init(&error);
    Check(lw_document_orientation_classify_bgr_u8(Orientation(), image.pixels.data(), image.pixels.size(),
        image.width, image.height, image.stride(), &rotation.degrees, &rotation.score, &error), &error);
    return rotation;
}

void ApiV1::Unwarp(BgrImage& image) {
    lw_error error;
    lw_error_init(&error);
    Check(lw_document_unwarper_run_bgr_u8(Unwarper(), image.pixels.data(), image.pixels.size(),
        image.width, image.height, image.stride(), image.pixels.data(), image.pixels.size(),
        image.stride(), &error), &error);
}

void ApiV1::DetectJson(std::ostream& json, const BgrImage& image, const Options& options) {
    auto* detector = Detector(options.model);
    lw_detector_info info;
    lw_detector_info_init(&info);
    Check(lw_detector_get_info(detector, &info));
    std::vector<lw_detection_box> boxes(info.max_candidates);
    lw_detection_result result;
    lw_detection_result_init(&result);
    lw_error error;
    lw_error_init(&error);
    Check(lw_detector_detect_bgr_u8(detector, image.pixels.data(), image.pixels.size(), image.width,
        image.height, image.stride(), boxes.data(), static_cast<uint32_t>(boxes.size()), &result, &error), &error);
    json << "\"boxes\":[";
    for (uint32_t i = 0; i < result.box_count; ++i) {
        if (i) json << ',';
        json << "{\"score\":" << boxes[i].score;
        Geometry(json, Quad(boxes[i]));
        json << '}';
    }
    json << ']';
}

struct LineResult {
    std::string text;
    float score;
};

lw_recognition_run_options RunOptions(const Options& options, Alignments* alignments) {
    return {sizeof(lw_recognition_run_options), options.filtered() ? 1u : 0u,
            options.allow(), options.block(), alignments ? CaptureSpan : nullptr, alignments};
}

LineResult ReadLine(lw_recognizer* recognizer, const BgrImage& image,
                    const lw_recognition_run_options* options = nullptr) {
    lw_recognizer_info info;
    lw_recognizer_info_init(&info);
    Check(lw_recognizer_get_info(recognizer, &info));
    const auto capacity = static_cast<size_t>(info.max_text_capacity);
    if (capacity != info.max_text_capacity) throw std::runtime_error("Invalid recognition capacity.");
    std::vector<char> text(capacity);
    lw_recognition_result result;
    lw_recognition_result_init(&result);
    lw_error error;
    lw_error_init(&error);
    Check(lw_recognizer_recognize_bgr_u8_with_options(recognizer, image.pixels.data(), image.pixels.size(),
        image.width, image.height, image.stride(), text.data(), text.size(), &result, options, &error), &error);
    return {text.data(), result.score};
}

void ApiV1::RecognizeJson(std::ostream& json, const BgrImage& image, const Options& options) {
    Alignments alignments(options.characters ? 1 : 0);
    const auto run_options = RunOptions(options, options.characters ? &alignments : nullptr);
    const auto result = ReadLine(Recognizer(options), image, &run_options);
    if (alignments.failed) throw std::runtime_error("Unable to collect CTC spans.");
    json << "\"text\":" << Quote(result.text) << ",\"score\":" << result.score;
    if (options.characters) {
        const auto w = static_cast<float>(image.width), h = static_cast<float>(image.height);
        const lw_detection_box box{0, 0, w, 0, w, h, 0, h, 1, 0};
        Characters(json, alignments.lines[0], box, 0, {});
    }
}

std::string TableHtml(const std::vector<float>& probabilities, uint32_t steps,
                      const OcrOutput& output, const std::vector<uint32_t>& assignments) {
    uint32_t bytes = 0;
    const auto format = [&](char* html, uint32_t capacity) {
        return lw_table_structure_format_html_with_text(probabilities.data(), steps, output.lines.data(),
            assignments.data(), static_cast<uint32_t>(output.lines.size()), output.text.data(),
            output.text.size(), html, capacity, &bytes);
    };
    Check(format(nullptr, 0));
    std::vector<char> html(bytes);
    Check(format(html.data(), bytes));
    return std::string("<html><body>") + html.data() + "</body></html>";
}

std::pair<std::string, std::string> ApiV1::TableJson(std::ostream& json, const BgrImage& image,
                                                    const Options& options, bool region) {
    uint32_t type = 0, steps = 0;
    float type_score = 0;
    lw_error error;
    lw_error_init(&error);
    Check(lw_table_classifier_classify_bgr_u8(TableClassifier(), image.pixels.data(), image.pixels.size(),
        image.width, image.height, image.stride(), &type, &type_score, &error), &error);
    std::vector<float> probabilities(501 * 50), boxes(501 * 8);
    Check(lw_table_structure_run_bgr_u8(Table(), image.pixels.data(), image.pixels.size(), image.width,
        image.height, image.stride(), probabilities.data(), boxes.data(), 501, &steps, &error), &error);
    const auto text = Ocr(options).Run(image);
    std::vector<uint32_t> assignments(text.lines.size());
    Check(lw_table_structure_match_lines(probabilities.data(), boxes.data(), steps, text.lines.data(),
        static_cast<uint32_t>(text.lines.size()), assignments.data()));
    auto html = TableHtml(probabilities, steps, text, assignments);
    auto full_text = LinesText(text);
    json << "\"type\":\"" << (type == 0 ? "wired" : "wireless") << "\",\"typeScore\":" << type_score
         << ",\"html\":" << Quote(html);
    if (!region) json << ",\"structureHtml\":" << Quote(TableHtml(probabilities, steps, {}, {}))
                      << ",\"text\":" << Quote(full_text);
    json << ",\"cells\":[";
    bool first = true;
    double score_sum = 0;
    uint32_t tokens = 0;
    for (uint32_t i = 0; i < steps; ++i) {
        const float* row = probabilities.data() + static_cast<size_t>(i) * 50;
        const auto token = std::max_element(row, row + 50) - row;
        if (token == 49) break;
        score_sum += row[token];
        ++tokens;
        if (token != 7 && token != 48) continue;
        if (!first) json << ',';
        first = false;
        json << '{';
        auto cell = Json();
        Geometry(cell, Quad(boxes.data() + static_cast<size_t>(i) * 8), true);
        json << cell.str().substr(1) << '}';
    }
    json << "],\"structureScore\":" << (tokens ? score_sum / tokens : 0);
    return {std::move(html), std::move(full_text)};
}

struct SealLine {
    Polygon polygon;
    float score;
};

struct SealCapture {
    std::vector<SealLine> lines;
    bool failed = false;
};

void CaptureSeal(void* context, const lw_polygon_point* points, uint32_t count, float score) {
    auto& capture = *static_cast<SealCapture*>(context);
    if (count == 0) return;
    try {
        capture.lines.push_back({Polygon(points, points + count), score});
    } catch (...) {
        capture.failed = true;
    }
}

std::string ApiV1::SealLines(std::ostream& json, const BgrImage& image, const Options& options) {
    SealCapture capture;
    lw_error error;
    lw_error_init(&error);
    lw_detection_result result;
    lw_detection_result_init(&result);
    Check(lw_seal_detector_detect_bgr_u8(SealDetector(), image.pixels.data(), image.pixels.size(), image.width,
        image.height, image.stride(), CaptureSeal, &capture, &result, &error), &error);
    if (capture.failed) throw std::runtime_error("Unable to collect seal polygons.");
    json << '[';
    std::string text;
    bool first = true;
    for (const auto& item : capture.lines) {
        auto* recognizer = Recognizer(options);
        const auto recognize_crop = [&](decltype(&lw_seal_rectify_bgr_u8) rectify) {
            uint64_t bytes = 0;
            BgrImage crop;
            const auto count = static_cast<uint32_t>(item.polygon.size());
            if (rectify(image.pixels.data(), image.pixels.size(), image.width, image.height, image.stride(),
                        item.polygon.data(), count, nullptr, 0, &crop.width, &crop.height, &bytes) != LW_STATUS_OK ||
                bytes / 3 > kMaxImagePixels || !bytes) return LineResult{"", 0};
            crop.pixels.resize(static_cast<size_t>(bytes));
            Check(rectify(image.pixels.data(), image.pixels.size(), image.width, image.height, image.stride(),
                item.polygon.data(), count, crop.pixels.data(), bytes, &crop.width, &crop.height, &bytes));
            return ReadLine(recognizer, crop);
        };
        auto recognition = recognize_crop(lw_seal_rectify_bgr_u8);
        if (recognition.score < 0.7f) {
            auto retry = recognize_crop(lw_seal_rectify_rectangle_bgr_u8);
            if (retry.score > recognition.score) recognition = std::move(retry);
        }
        if (!first) json << ',';
        first = false;
        if (!recognition.text.empty()) {
            if (!text.empty()) text += '\n';
            text += recognition.text;
        }
        json << "{\"text\":" << Quote(recognition.text) << ",\"score\":" << recognition.score
             << ",\"detectionScore\":" << item.score;
        Geometry(json, item.polygon);
        json << '}';
    }
    json << ']';
    return text;
}

std::string MarkdownEscape(const std::string& text) {
    std::string escaped;
    for (char ch : text) {
        if (std::string("\\`*_{}[]()<>#+-.!|").find(ch) != std::string::npos) escaped += '\\';
        escaped += ch;
    }
    return escaped;
}

void AppendParagraph(std::string& output, const std::string& text) {
    if (text.empty()) return;
    if (!output.empty()) output += "\n\n";
    output += text;
}

std::vector<size_t> DocumentFlow(const std::vector<lw_layout_v4_region>& regions) {
    std::vector<size_t> ordered, floating;
    for (size_t i = 0; i < regions.size(); ++i)
        (regions[i].reading_order ? ordered : floating).push_back(i);
    std::vector<std::vector<size_t>> slots(ordered.size() + 1);
    for (auto i : floating) {
        size_t at = 0;
        for (size_t j = 0; j < ordered.size(); ++j)
            if (regions[ordered[j]].bounds[1] <= regions[i].bounds[1]) at = j + 1;
        slots[at].push_back(i);
    }
    std::vector<size_t> flow;
    for (size_t at = 0; at < slots.size(); ++at) {
        auto& items = slots[at];
        std::stable_sort(items.begin(), items.end(), [&](size_t a, size_t b) {
            return regions[a].bounds[0] < regions[b].bounds[0];
        });
        std::vector<std::vector<size_t>> columns;
        for (auto i : items) {
            const auto* a = regions[i].bounds;
            const auto column = std::find_if(columns.begin(), columns.end(), [&](const std::vector<size_t>& members) {
                return std::any_of(members.begin(), members.end(), [&](size_t j) {
                    const auto* b = regions[j].bounds;
                    const auto overlap = std::min(a[2], b[2]) - std::max(a[0], b[0]);
                    return 2.0 * overlap >= std::min(a[2] - a[0], b[2] - b[0]);
                });
            });
            if (column == columns.end()) columns.push_back({i});
            else column->push_back(i);
        }
        for (auto& column : columns) {
            std::stable_sort(column.begin(), column.end(), [&](size_t a, size_t b) {
                return regions[a].bounds[1] < regions[b].bounds[1];
            });
            flow.insert(flow.end(), column.begin(), column.end());
        }
        if (at < ordered.size()) flow.push_back(ordered[at]);
    }
    return flow;
}

void ApiV1::LayoutJson(std::ostream& json, const BgrImage& image, const Options& options,
                       const Rotation& rotation, bool document, Timings& timings) {
    const auto started = Clock::now();
    std::unique_ptr<lw_document_layout_v4_output> raw(new lw_document_layout_v4_output);
    lw_error error;
    lw_error_init(&error);
    Check(lw_document_layout_v4_run_bgr_u8(Layout(), image.pixels.data(), image.pixels.size(),
        image.width, image.height, image.stride(), raw.get(), &error), &error);
    std::vector<lw_layout_v4_region> regions(LW_DOCUMENT_LAYOUT_V4_QUERIES);
    uint32_t count = 0;
    Check(lw_document_layout_v4_regions(raw.get(), image.width, image.height, 0.5f,
        regions.data(), static_cast<uint32_t>(regions.size()), &count));
    if (document) timings.layout = Elapsed(started);
    regions.resize(count);
    std::stable_partition(regions.begin(), regions.end(), [](const lw_layout_v4_region& r) {
        return r.reading_order != 0;
    });
    std::vector<std::pair<std::string, std::string>> content(document ? count : 0);
    uint32_t turns = 0;
    double homography[9]{};
    const auto correction = lw_document_layout_v4_plan_correction(image.width, image.height,
        raw->deformation, &turns, homography);
    json << "\"regions\":[";
    for (uint32_t i = 0; i < count; ++i) {
        const auto& region = regions[i];
        const auto label = std::string(kLayoutLabels[region.class_id]);
        if (i) json << ',';
        json << "{\"label\":" << Quote(label);
        if (!document) json << ",\"classId\":" << region.class_id;
        json << ",\"score\":" << region.score << ",\"order\":";
        if (region.reading_order) json << region.reading_order;
        else json << "null";
        Geometry(json, rotation.ToSource(Polygon(region.corners, region.corners + 4)));
        if (document) {
            auto& paragraph = content[i].first;
            auto& markdown = content[i].second;
            const bool seal = label == "seal";
            const bool table = label == "table" && options.tables;
            const bool skipped = (seal && !options.seals) || label == "chart" || label == "image" ||
                label == "header_image" || label == "footer_image" || label == "display_formula" ||
                label == "inline_formula";
            if (skipped) {
                json << ",\"kind\":\"skipped\"";
                markdown = "<!-- " + label + " -->";
            } else {
                BgrImage crop;
                uint64_t bytes = 0;
                const auto rectify = [&](uint8_t* pixels, uint64_t capacity) {
                    return lw_document_layout_v4_rectify_bgr_u8(image.pixels.data(), image.pixels.size(),
                        image.width, image.height, image.stride(), &region, raw->deformation, pixels, capacity,
                        &crop.width, &crop.height, &bytes, nullptr);
                };
                Check(rectify(nullptr, 0));
                if (!bytes) {
                    json << ",\"kind\":\"skipped\"}";
                    continue;
                }
                if (bytes / 3 > kMaxImagePixels) throw ApiError(422, "image_too_large", "Region crop is too large.");
                crop.pixels.resize(static_cast<size_t>(bytes));
                Check(rectify(crop.pixels.data(), crop.pixels.size()));
                json << ",\"crop\":{\"width\":" << crop.width << ",\"height\":" << crop.height << "},\"kind\":";
                if (table) {
                    json << "\"table\",\"table\":{";
                    const auto result = TableJson(json, crop, options, true);
                    json << "},\"text\":" << Quote(result.second);
                    markdown = result.first;
                    paragraph = result.second;
                } else if (seal) {
                    json << "\"seal\",\"seal\":";
                    auto seal_options = options;
                    seal_options.language = "zh";
                    const auto seal_text = SealLines(json, crop, seal_options);
                    json << ",\"text\":" << Quote(seal_text);
                    paragraph = seal_text;
                    std::istringstream lines(seal_text);
                    std::string line;
                    while (std::getline(lines, line)) {
                        if (!markdown.empty()) markdown += '\n';
                        markdown += "> " + MarkdownEscape(line);
                    }
                } else {
                    const auto result = Ocr(options).Run(crop);
                    const auto lines = LinesText(result);
                    json << "\"text\",\"text\":" << Quote(lines) << ',';
                    OcrLines(json, result, {}, nullptr, true);
                    if (label != "header" && label != "footer" && label != "number") {
                        paragraph = lines;
                        std::replace(paragraph.begin(), paragraph.end(), '\n', ' ');
                        const char* heading = label == "doc_title" ? "# " : (label == "paragraph_title" ? "## " : "");
                        if (!paragraph.empty()) markdown = heading + MarkdownEscape(paragraph);
                    }
                }
            }
        }
        json << '}';
    }
    json << "],\"layout\":{\"deformation\":{\"rollDegrees\":" << raw->deformation[0]
         << ",\"quadrantConfidence\":" << raw->deformation[1] << ",\"shearDegrees\":" << raw->deformation[2]
         << ",\"keystoneX\":" << raw->deformation[3] << ",\"keystoneY\":" << raw->deformation[4]
         << "},\"correction\":{\"kind\":"
         << Quote(correction == LW_LAYOUT_CORRECTION_HOMOGRAPHY ? "homography" :
                  (correction == LW_LAYOUT_CORRECTION_QUARTER_TURN ? "quarter_turn" : "none"))
         << ",\"quarterTurns\":" << (correction == LW_LAYOUT_CORRECTION_QUARTER_TURN ? turns : 0);
    if (correction == LW_LAYOUT_CORRECTION_HOMOGRAPHY) {
        json << ",\"homography\":[";
        for (size_t i = 0; i < 9; ++i) {
            if (i) json << ',';
            json << homography[i];
        }
        json << ']';
    }
    json << "}}";
    if (document) {
        std::string text, markdown;
        for (size_t i : DocumentFlow(regions)) {
            AppendParagraph(text, content[i].first);
            AppendParagraph(markdown, content[i].second);
        }
        json << ",\"text\":" << Quote(text) << ",\"markdown\":" << Quote(markdown);
    }
}

void ApiV1::Infer(const httplib::Request& request, httplib::Response& response,
                  const std::string& route, const std::string& id) {
    Timings timings;
    const auto upload = ParseUpload(request);
    if (upload.bytes->size() > max_upload_)
        throw ApiError(413, "payload_too_large", "The uploaded image exceeds the configured size limit.");
    const auto options = ParseOptions(route, upload.fields, default_model_, default_language_, default_orientation_);
    const auto queued = Clock::now();
    Enter(&request);
    timings.queue = Elapsed(queued);
    try {
        const auto decoding = Clock::now();
        auto image = DecodeUpload(*upload.bytes, max_pixels_);
        timings.decode = Elapsed(decoding);
        uint32_t page_width = image.width, page_height = image.height;
        const bool unwarped = options.unwarp || route == "unwarp";
        Rotation rotation;
        if (options.orientation || route == "orientation") {
            const auto started = Clock::now();
            rotation = ReadOrientation(image);
            if (options.orientation && rotation.degrees) image = DeskewRotation(image, rotation);
            timings.orientation = Elapsed(started);
        }
        Rotation mapping = rotation;
        if (unwarped) {
            const auto started = Clock::now();
            Unwarp(image);
            timings.unwarp = Elapsed(started);
            page_width = image.width;
            page_height = image.height;
            mapping = {};
        }
        auto json = Json();
        json << '{';
        const auto inference = Clock::now();
        if (route == "ocr") {
            auto& engine = Ocr(options);
            Alignments alignments(options.characters ? engine.max_lines() : 0);
            const auto run_options = RunOptions(options, options.characters ? &alignments : nullptr);
            const auto result = engine.Run(image, &run_options);
            if (alignments.failed) throw std::runtime_error("Unable to collect OCR CTC spans.");
            json << "\"text\":" << Quote(LinesText(result)) << ',';
            OcrLines(json, result, mapping, options.characters ? &alignments : nullptr);
        } else if (route == "layout" || route == "document") {
            LayoutJson(json, image, options, mapping, route == "document", timings);
        } else if (route == "orientation") {
            json << "\"degrees\":" << rotation.degrees << ",\"score\":" << rotation.score;
        } else if (route == "detect") {
            DetectJson(json, image, options);
        } else if (route == "classify") {
            lw_classification_result result;
            lw_classification_result_init(&result);
            lw_error error;
            lw_error_init(&error);
            Check(lw_classifier_classify_bgr_u8(Classifier(), image.pixels.data(), image.pixels.size(),
                image.width, image.height, image.stride(), &result, &error), &error);
            json << "\"angle\":" << (result.label ? 180 : 0) << ",\"score\":" << result.score;
        } else if (route == "recognize") {
            RecognizeJson(json, image, options);
        } else if (route == "table") {
            TableJson(json, image, options);
        } else if (route == "seal") {
            json << "\"lines\":";
            const auto text = SealLines(json, image, options);
            json << ",\"text\":" << Quote(text);
        } else if (route == "unwarp" && options.format != "json") {
            const bool png = options.format == "png";
            auto encoded = EncodeUpload(image, png);
            timings.Write(json, response);
            SetCommonHeaders(response, id);
            response.set_header("Content-Disposition", png ? "attachment; filename=unwarped.png" :
                                                            "attachment; filename=unwarped.jpg");
            response.status = 200;
            response.set_content(std::move(encoded), png ? "image/png" : "image/jpeg");
            Leave(false);
            return;
        } else {
            json << "\"image\":";
            ImageJson(json, image);
        }
        timings.inference = std::max(0.0, Elapsed(inference) - timings.layout);
        if (route == "ocr" || route == "document" || route == "recognize" || route == "seal" ||
            route == "table" || route == "detect") {
            json << ",\"model\":" << Quote(route == "recognize" && options.language != "zh"
                ? options.language : options.model);
        }
        if (route == "ocr" || route == "document" || route == "recognize")
            json << ",\"language\":" << Quote(options.language);
        if (route == "orientation") rotation.applied = false;
        PageJson(json, page_width, page_height, unwarped, rotation,
                 options.unwarp && options.return_image ? &image : nullptr);
        timings.Write(json, response);
        json << '}';
        SetJson(response, 200, json.str(), id);
    } catch (...) {
        Leave(true);
        throw;
    }
    Leave(false);
}

void ApiV1::Enter(const httplib::Request* request) {
    std::unique_lock<std::mutex> lock(queue_mutex_);
    if (active_) {
        if (request && queued_ >= max_queue_) {
            ++rejected_;
            throw ApiError(503, "server_busy", "The inference queue is full.");
        }
        ++queued_;
        while (active_) {
            queue_changed_.wait_for(lock, std::chrono::milliseconds(100));
            if (request && request->is_connection_closed()) {
                --queued_;
                ++canceled_;
                queue_changed_.notify_one();
                throw ApiError(499, "request_canceled", "The client closed the connection.");
            }
        }
        --queued_;
    }
    active_ = true;
    active_start_ = Clock::now();
}

void ApiV1::Leave(bool fault) {
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        active_ = false;
        if (fault) ++faulted_;
        else {
            auto& slot = recent_ms_[completed_ % recent_ms_.size()];
            completed_ms_ -= slot;
            slot = Elapsed(active_start_);
            completed_ms_ += slot;
            ++completed_;
        }
    }
    queue_changed_.notify_one();
}

void ApiV1::LoadModel(const std::string& id) {
    Options options;
    options.model = "tiny";
    options.language = "zh";
    if (Includes(kVariants, id)) { options.model = id; Ocr(options); }
    else if (id == "orientation") Orientation();
    else if (id == "layout") Layout();
    else if (id == "table") Table();
    else if (id == "seal") SealDetector();
    else if (id == "unwarp") Unwarper();
    else if (IsLanguage(id) && id != "zh") { options.language = id; Recognizer(options); }
    else throw ApiError(404, "not_found", "Unknown model id.");
}

void ApiV1::Preload() {
    auto value = Normalize(Environment("OCR__Preload"));
    if (value.empty()) return;
    std::vector<std::string> ids;
    std::replace(value.begin(), value.end(), ',', ' ');
    std::replace(value.begin(), value.end(), ';', ' ');
    std::istringstream list(value);
    std::string entry;
    while (list >> entry) ids.push_back(entry);
    if (std::find(ids.begin(), ids.end(), "all") != ids.end()) {
        ids.clear();
        for (const auto& item : models_) if (item.second.size) ids.push_back(item.first);
    }
    for (const auto& requested : ids)
        if (!models_.count(requested)) throw std::runtime_error("Unknown OCR__Preload model: " + requested);
    if (ids.empty()) return;
    ready_ = false;
    preload_worker_ = std::thread([this, ids] {
        bool loaded = true;
        for (const auto& model : ids) {
            Enter();
            try {
                LoadModel(model);
                Leave(false);
            } catch (const std::exception& error) {
                Leave(true);
                loaded = false;
                Log("preload model=" + model + " detail=" + error.what());
            }
        }
        ready_ = loaded;
    });
}

void ApiV1::WriteState(std::ostream& json, const std::string& id) const {
    const auto& state = models_.at(id);
    const std::string kind = Includes(kVariants, id) ? "ocr" : Includes(kExtensions, id) ? id : "language";
    std::string name = id;
    if (kind == "ocr") name = "PP-OCRv6 " + id;
    if (id == "orientation") name = "PP-LCNet_x1_0_doc_ori";
    if (id == "layout") name = "PP-DocLayoutV4";
    if (id == "table") name = "SLANet_plus";
    if (id == "seal") name = "PP-OCRv4_mobile_seal_det";
    if (id == "unwarp") name = "UVDoc";
    for (const auto& lang : kLanguages) if (id == lang.id) name = lang.name;
    const auto status = std::string(state.status.load());
    json << "{\"id\":" << Quote(id) << ",\"kind\":" << Quote(kind) << ",\"name\":" << Quote(name)
         << ",\"status\":" << Quote(status);
    if (state.size) json << ",\"sizeBytes\":" << state.size;
    if (state.load_ms > 0) json << ",\"loadMs\":" << state.load_ms.load();
    if (status == "failed") json << ",\"error\":\"Unable to load model.\"";
    json << '}';
}

void ApiV1::WriteModels(std::ostream& json) const {
    json << "{\"models\":[";
    bool first = true;
    for (const auto& item : models_) {
        if (!first) json << ',';
        first = false;
        WriteState(json, item.first);
    }
    json << "],\"languages\":[";
    first = true;
    for (const auto& lang : kLanguages) {
        if (!first) json << ',';
        first = false;
        json << "{\"code\":" << Quote(lang.id) << ",\"name\":" << Quote(lang.name)
             << ",\"nativeName\":" << Quote(lang.native_name) << '}';
    }
    json << "],\"characterPresets\":[\"digits\",\"ascii\"],\"defaults\":{\"model\":" << Quote(default_model_)
         << ",\"language\":" << Quote(default_language_) << ",\"orientation\":"
         << (default_orientation_ ? "true" : "false") << "}}";
}

std::string CpuModel() {
#if defined(_WIN32)
    char name[256]{};
    DWORD bytes = sizeof(name);
    if (RegGetValueA(HKEY_LOCAL_MACHINE, "HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0",
        "ProcessorNameString", RRF_RT_REG_SZ, nullptr, name, &bytes) == ERROR_SUCCESS) return name;
#elif defined(__APPLE__)
    char name[256]{};
    size_t bytes = sizeof(name);
    if (sysctlbyname("machdep.cpu.brand_string", name, &bytes, nullptr, 0) == 0) return name;
#else
    std::ifstream cpu("/proc/cpuinfo");
    std::string line;
    while (std::getline(cpu, line)) {
        const auto colon = line.find(':');
        if (colon == std::string::npos ||
            (line.compare(0, 10, "model name") != 0 && line.compare(0, 8, "Hardware") != 0)) continue;
        const auto first = line.find_first_not_of(" \t", colon + 1);
        if (first != std::string::npos) return line.substr(first);
    }
#endif
#if !defined(_WIN32)
    struct utsname info{};
    if (uname(&info) == 0) return info.machine;
#endif
    return "unknown";
}

void ApiV1::WriteSystem(std::ostream& json) {
    uint64_t peak = 0;
    uint64_t current = 0;
    uint64_t available = 0;
    const char* os;
#if defined(_M_ARM64) || defined(__aarch64__)
    const char* architecture = "arm64";
#elif defined(_M_X64) || defined(__x86_64__)
    const char* architecture = "x64";
#elif defined(_M_IX86) || defined(__i386__)
    const char* architecture = "x86";
#elif defined(__loongarch64)
    const char* architecture = "loongarch64";
#else
    const char* architecture = "unknown";
#endif
    bool container = false;
#if defined(_WIN32)
    os = "Windows";
    PROCESS_MEMORY_COUNTERS memory{};
    if (GetProcessMemoryInfo(GetCurrentProcess(), &memory, sizeof(memory))) {
        peak = memory.PeakWorkingSetSize;
        current = memory.WorkingSetSize;
    }
    MEMORYSTATUSEX physical{};
    physical.dwLength = sizeof(physical);
    if (GlobalMemoryStatusEx(&physical)) available = physical.ullTotalPhys;
#else
#if defined(__APPLE__)
    os = "macOS";
    constexpr uint64_t rss_multiplier = 1;
#else
    os = "Linux";
    constexpr uint64_t rss_multiplier = 1024;
#endif
    struct rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage) == 0) peak = static_cast<uint64_t>(usage.ru_maxrss) * rss_multiplier;
#if defined(__linux__)
    container = access("/.dockerenv", F_OK) == 0 ||
        access("/run/.containerenv", F_OK) == 0;
    std::ifstream statm("/proc/self/statm");
    uint64_t pages = 0, resident = 0;
    const auto page_bytes = sysconf(_SC_PAGESIZE);
    if (page_bytes > 0 && (statm >> pages >> resident)) current = resident * static_cast<uint64_t>(page_bytes);
    const auto physical_pages = sysconf(_SC_PHYS_PAGES);
    if (page_bytes > 0 && physical_pages > 0)
        available = static_cast<uint64_t>(page_bytes) * static_cast<uint64_t>(physical_pages);
    for (const auto* path : {"/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"}) {
        std::ifstream cgroup(path);
        uint64_t limit = 0;
        if ((cgroup >> limit) && limit && (!available || limit < available)) available = limit;
    }
#elif defined(__APPLE__)
    mach_task_basic_info_data_t memory{};
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, reinterpret_cast<task_info_t>(&memory), &count) == KERN_SUCCESS)
        current = memory.resident_size;
    size_t count_bytes = sizeof(available);
    sysctlbyname("hw.memsize", &available, &count_bytes, nullptr, 0);
#endif
#endif
    const auto cpu = lw_get_cpu_capabilities();
    const auto cpu_model = CpuModel();
    auto iso8601 = Json();
    std::tm utc{};
#if defined(_WIN32)
    gmtime_s(&utc, &started_wall_);
#else
    gmtime_r(&started_wall_, &utc);
#endif
    iso8601 << std::put_time(&utc, "%Y-%m-%dT%H:%M:%SZ");
#if defined(NDEBUG)
    const char* build = "Release";
#else
    const char* build = "Debug";
#endif
    std::lock_guard<std::mutex> lock(queue_mutex_);
    json << "{\"server\":{\"version\":" << Quote(LW_HTTP_VERSION) << ",\"libraryVersion\":"
         << Quote(LW_HTTP_VERSION) << ",\"build\":" << Quote(build) << ",\"startedAt\":" << Quote(iso8601.str())
         << ",\"uptimeSeconds\":" << Elapsed(started_) / 1000 << ",\"ready\":" << (ready_ ? "true" : "false")
         << "},\"runtime\":{\"framework\":\"Native C/C++\",\"os\":" << Quote(os) << ",\"architecture\":"
         << Quote(architecture) << ",\"container\":" << (container ? "true" : "false")
         << "},\"hardware\":{\"cpuName\":" << Quote(cpu_model) << ",\"logicalCores\":"
         << std::thread::hardware_concurrency() << ",\"instructionSets\":[" << Quote(lw_simd_level_name(cpu.simd));
    if (cpu.has_fma) json << ",\"FMA\"";
    json << "],\"backend\":\"Cpu\"},\"memory\":{\"peakWorkingSetBytes\":" << peak
         << ",\"workingSetBytes\":" << current << ",\"managedHeapBytes\":0,\"availableBytes\":" << available
         << "},\"limits\":{\"maxUploadBytes\":" << max_upload_ << ",\"maxImagePixels\":" << max_pixels_
         << ",\"maxConcurrency\":1,\"maxQueue\":" << max_queue_ << "},\"gate\":{\"active\":"
         << (active_ ? 1 : 0) << ",\"queued\":" << queued_ << ",\"completed\":" << completed_
         << ",\"rejected\":" << rejected_ << ",\"canceled\":" << canceled_ << ",\"faulted\":" << faulted_
         << ",\"averageMs\":" << (completed_ ? completed_ms_ /
            static_cast<double>(std::min<uint64_t>(completed_, recent_ms_.size())) : 0)
         << "},\"apiKeyRequired\":" << (api_key_.empty() ? "false" : "true") << '}';
}

void ApiV1::Dispatch(const httplib::Request& request, httplib::Response& response, const std::string& route) {
    const auto id = RequestId(request);
    try {
        auto json = Json();
        if (route == "live" || route == "ready") {
            const bool ready = route == "live" || ready_;
            json << "{\"status\":\"" << (ready ? (route == "live" ? "ok" : "ready") : "starting") << "\"}";
            SetJson(response, ready ? 200 : 503, json.str(), id);
            return;
        }
        if (!KeyMatches(request, api_key_)) throw ApiError(401, "unauthorized", "A valid API key is required.");
        if (route == "models") {
            WriteModels(json);
        } else if (route == "system") {
            WriteSystem(json);
        } else if (route == "load") {
            const auto model = Normalize(request.matches[1].str());
            const auto entry = models_.find(model);
            if (entry == models_.end()) throw ApiError(404, "not_found", "Unknown model id.");
            if (std::string(entry->second.status.load()) != "loaded") {
                Enter(&request);
                try {
                    LoadModel(model);
                } catch (...) {
                    Leave(true);
                    throw;
                }
                Leave(false);
            }
            WriteState(json, model);
        } else {
            Infer(request, response, route, id);
            return;
        }
        SetJson(response, 200, json.str(), id);
    } catch (const ApiError& error) {
        if (error.code() == "server_busy") response.set_header("Retry-After", "1");
        if (error.status() >= 500 && error.code() != "server_busy")
            Problem(response, id, ApiError(500, "internal_error", "Inference failed."));
        else if (error.code() == "ocr_failed") {
            Log("request_id=" + id + " detail=" + error.what());
            Problem(response, id, ApiError(500, "internal_error", "Inference failed."));
        } else Problem(response, id, error);
    } catch (const std::exception& error) {
        Log("request_id=" + id + " route=" + route + " detail=" + error.what());
        Problem(response, id, ApiError(500, "internal_error", "Inference failed."));
    }
}

}  // namespace

void RegisterApiV1(httplib::Server& server, const Config& config, OcrEngine& legacy) {
    auto api = std::make_shared<ApiV1>(config, legacy);
    api->Preload();
    const auto api_key = Environment("OCR__ApiKey");
    if (!api_key.empty()) {
        server.set_pre_routing_handler([api_key](const httplib::Request& request, httplib::Response& response) {
            if (request.path.compare(0, 5, "/api/") != 0 || KeyMatches(request, api_key))
                return httplib::Server::HandlerResponse::Unhandled;
            Problem(response, RequestId(request), ApiError(401, "unauthorized", "A valid API key is required."));
            return httplib::Server::HandlerResponse::Handled;
        });
    }
    for (const auto* route : kPostRoutes) {
        server.Post(std::string("/api/v1/") + route, [api, route](const httplib::Request& request,
                                                               httplib::Response& response) {
            api->Dispatch(request, response, route);
        });
    }
    for (const auto* route : {"system", "models", "live", "ready"}) {
        const auto prefix = std::string(route) == "system" || std::string(route) == "models" ? "/api/v1/" : "/health/";
        server.Get(std::string(prefix) + route, [api, route](const httplib::Request& request,
                                                            httplib::Response& response) {
            api->Dispatch(request, response, route);
        });
    }
    server.Post(R"(/api/v1/models/([^/]+)/load)", [api](const httplib::Request& request, httplib::Response& response) {
        api->Dispatch(request, response, "load");
    });
}

bool HandleApiV1Error(const httplib::Request& request, httplib::Response& response) {
    const auto& path = request.path;
    const std::string prefix = "/api/v1";
    if (path != prefix && path.compare(0, prefix.size() + 1, prefix + "/") != 0 &&
        path != "/health/live" && path != "/health/ready") return false;
    const auto id = RequestId(request);
    if (response.status == 413) {
        Problem(response, id, ApiError(413, "payload_too_large", "Request body is too large."));
        return true;
    }
    if (response.status == 400) {
        Problem(response, id, ApiError(400, "invalid_argument", "Malformed request.", "file"));
        return true;
    }
    if (response.status >= 500) {
        Problem(response, id, ApiError(500, "internal_error", "Internal server error."));
        return true;
    }
    const bool get = path == "/api/v1/system" || path == "/api/v1/models" ||
                     path == "/health/live" || path == "/health/ready";
    const std::string route = path.size() > prefix.size() ? path.substr(prefix.size() + 1) : "";
    const auto slash = route.find('/', 7);
    const bool load = route.compare(0, 7, "models/") == 0 && slash != std::string::npos &&
                      slash != 7 && route.substr(slash) == "/load";
    if ((get && request.method != "GET" && request.method != "HEAD") ||
        ((load || Includes(kPostRoutes, route)) && request.method != "POST")) {
        response.set_header("Allow", get ? "GET, HEAD" : "POST");
        Problem(response, id, ApiError(405, "method_not_allowed", "HTTP method is not allowed."));
    } else {
        Problem(response, id, ApiError(404, "not_found", "Unknown route."));
    }
    return true;
}

}  // namespace lw_http
