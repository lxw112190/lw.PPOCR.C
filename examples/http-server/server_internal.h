#ifndef LW_HTTP_SERVER_INTERNAL_H
#define LW_HTTP_SERVER_INTERNAL_H

#ifndef LW_HTTP_THREAD_POOL_COUNT
#  if (defined(_WIN32) && !defined(_WIN64)) || \
      (defined(__SIZEOF_POINTER__) && __SIZEOF_POINTER__ == 4)
#    define LW_HTTP_THREAD_POOL_COUNT 2
#  else
#    define LW_HTTP_THREAD_POOL_COUNT 8
#  endif
#endif
#define CPPHTTPLIB_THREAD_POOL_COUNT LW_HTTP_THREAD_POOL_COUNT

#include "lw_infer.h"

#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace httplib {
class Server;
struct Request;
struct Response;
}

namespace lw_http {

constexpr uint64_t kMaxImagePixels = UINT64_C(40000000);
constexpr size_t kMaxUploadBytes = (sizeof(void*) == 4u ? 10u : 50u) * 1024u * 1024u;

struct Config {
    std::string host;
    int port;
    std::string models;
    std::string model_root;
    std::string web_root;
    bool use_classifier;
    uint32_t ocr_workers;
    uint32_t rec_max_width;
    Config();
};

struct BgrImage {
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<uint8_t> pixels;
    uint32_t stride() const { return width * 3u; }
};

struct OcrOutput {
    uint32_t detected_count = 0;
    std::vector<lw_ocr_line> lines;
    std::string text;
};

class ApiError : public std::runtime_error {
public:
    ApiError(int status, const std::string& code, const std::string& message,
             const std::string& field = {})
        : std::runtime_error(message), status_(status), code_(code), field_(field) {}
    int status() const { return status_; }
    const std::string& code() const { return code_; }
    const std::string& field() const { return field_; }

private:
    int status_;
    std::string code_;
    std::string field_;
};

class OcrEngine {
public:
    explicit OcrEngine(const Config& config);
    OcrEngine(const Config& config, const std::string& detector, const std::string& classifier,
              const std::string& recognizer, const std::string& dictionary);
    OcrOutput Run(const BgrImage& image, const lw_recognition_run_options* options = nullptr);
    uint32_t max_lines() const { return info_.max_line_capacity; }

private:
    std::unique_ptr<lw_ocr, decltype(&lw_ocr_free)> handle_{nullptr, lw_ocr_free};
    lw_ocr_info info_;
    std::vector<lw_ocr_line> lines_;
    std::vector<char> text_;
    std::mutex mutex_;
};

void Log(const std::string& message);
std::string JsonEscape(const std::string& value);
std::string MakeRequestId();
std::string ParentPath(const std::string& path);
std::string JoinPath(const std::string& parent, const std::string& child);
std::string ModelPath(const std::string& directory, const std::string& name);
std::string LowerMediaType(const std::string& value);
BgrImage DecodeP6Ppm(const std::string& bytes, uint64_t max_pixels = kMaxImagePixels);
BgrImage DecodeBmp24(const std::string& bytes);
void SetCommonHeaders(httplib::Response& response, const std::string& request_id);
void SetJson(httplib::Response& response, int status, const std::string& body,
             const std::string& request_id);

void RegisterApiV1(httplib::Server& server, const Config& config, OcrEngine& legacy);
bool HandleApiV1Error(const httplib::Request& request, httplib::Response& response);
BgrImage DecodeUpload(const std::string& bytes, uint64_t max_pixels);
std::string EncodeUpload(const BgrImage& image, bool png);

}  // namespace lw_http

#endif
