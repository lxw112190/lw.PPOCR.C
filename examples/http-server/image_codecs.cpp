#include "server_internal.h"

#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_STDIO
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_ONLY_BMP
#define STBI_ONLY_GIF
#define STBI_MAX_DIMENSIONS 40000000
#define STB_IMAGE_WRITE_IMPLEMENTATION
#define STBI_WRITE_NO_STDIO
#if defined(_MSC_VER)
#pragma warning(push, 0)
#elif defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#pragma GCC diagnostic ignored "-Wunused-function"
#endif
#include "stb_image.h"
#include "stb_image_write.h"
#if defined(_MSC_VER)
#pragma warning(pop)
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstring>
#if defined(LW_HTTP_HAS_WEBP)
#include <webp/decode.h>
#endif
#if defined(LW_HTTP_HAS_TIFF)
#include <tiffio.h>
#endif
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <wincodec.h>
#endif

namespace lw_http {
namespace {

struct ByteView {
    const uint8_t* data;
    size_t size;
};

uint32_t ReadInteger(const uint8_t* p, size_t count, bool little_endian) {
    uint32_t value = 0;
    for (size_t i = 0; i < count; ++i)
        value = (value << 8) | p[little_endian ? count - 1 - i : i];
    return value;
}

ByteView FindExif(ByteView bytes) {
    const auto* p = bytes.data;
    if (bytes.size >= 8 && std::memcmp(p, "\x89PNG\r\n\x1a\n", 8) == 0) {
        for (size_t i = 8; bytes.size - i >= 12;) {
            size_t length = ReadInteger(p + i, 4, false);
            if (length > bytes.size - i - 12) break;
            if (std::memcmp(p + i + 4, "eXIf", 4) == 0) return {p + i + 8, length};
            i += length + 12;
        }
    } else if (bytes.size >= 2 && p[0] == 0xff && p[1] == 0xd8) {
        size_t i = 2;
        while (bytes.size - i >= 4 && p[i++] == 0xff) {
            while (i < bytes.size && p[i] == 0xff) ++i;
            if (bytes.size - i < 3) break;
            const uint8_t marker = p[i++];
            if (marker == 0xda || marker == 0xd9) break;
            if (marker == 0x01 || (marker >= 0xd0 && marker <= 0xd7)) continue;
            size_t length = ReadInteger(p + i, 2, false);
            if (length < 2 || length > bytes.size - i) break;
            if (marker == 0xe1 && length >= 8 && std::memcmp(p + i + 2, "Exif\0\0", 6) == 0)
                return {p + i + 8, length - 8};
            i += length;
        }
    } else if (bytes.size >= 12 && std::memcmp(p, "RIFF", 4) == 0 &&
               std::memcmp(p + 8, "WEBP", 4) == 0) {
        for (size_t i = 12; bytes.size - i >= 8;) {
            size_t length = ReadInteger(p + i + 4, 4, true);
            if (length > bytes.size - i - 8 || (length & 1u) > bytes.size - i - 8 - length) break;
            if (std::memcmp(p + i, "EXIF", 4) == 0) {
                size_t prefix = length >= 6 && std::memcmp(p + i + 8, "Exif\0\0", 6) == 0 ? 6u : 0u;
                return {p + i + 8 + prefix, length - prefix};
            }
            i += 8 + length + (length & 1u);
        }
    } else if (bytes.size >= 8 && ((p[0] == 'M' && p[1] == 'M') || (p[0] == 'I' && p[1] == 'I'))) {
        return bytes;
    }
    return {nullptr, 0u};
}

uint32_t ExifOrientation(ByteView bytes) {
    const ByteView exif = FindExif(bytes);
    if (exif.size < 8) return 1;
    const auto* p = exif.data;
    const bool little = p[0] == 'I' && p[1] == 'I';
    if ((!little && (p[0] != 'M' || p[1] != 'M')) || ReadInteger(p + 2, 2, little) != 42) return 1;
    const size_t directory = ReadInteger(p + 4, 4, little);
    if (directory > exif.size - 2) return 1;
    const size_t count = ReadInteger(p + directory, 2, little);
    if (count > (exif.size - directory - 2) / 12) return 1;
    for (size_t i = 0; i < count; ++i) {
        const auto* entry = p + directory + 2 + 12 * i;
        if (ReadInteger(entry, 2, little) == 274 && ReadInteger(entry + 2, 2, little) == 3 &&
            ReadInteger(entry + 4, 4, little) == 1) {
            const auto orientation = ReadInteger(entry + 8, 2, little);
            return orientation >= 1 && orientation <= 8 ? orientation : 1;
        }
    }
    return 1;
}

BgrImage ToBgr(const uint8_t* rgb, uint32_t width, uint32_t height, uint32_t orientation,
               bool alpha) {
    BgrImage image;
    image.width = orientation >= 5 ? height : width;
    image.height = orientation >= 5 ? width : height;
    image.pixels.resize(static_cast<size_t>(width) * height * 3);
    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) {
            uint32_t dx = x, dy = y;
            switch (orientation) {
                case 2: dx = width - 1 - x; break;
                case 3: dx = width - 1 - x; dy = height - 1 - y; break;
                case 4: dy = height - 1 - y; break;
                case 5: dx = y; dy = x; break;
                case 6: dx = height - 1 - y; dy = x; break;
                case 7: dx = height - 1 - y; dy = width - 1 - x; break;
                case 8: dx = y; dy = width - 1 - x; break;
                default: break;
            }
            const auto* pixel = rgb + (static_cast<size_t>(y) * width + x) * (alpha ? 4 : 3);
            auto* out = image.pixels.data() + (static_cast<size_t>(dy) * image.width + dx) * 3;
            const uint32_t opacity = alpha ? pixel[3] : 255;
            for (uint32_t channel = 0; channel < 3; ++channel)
                out[channel] = static_cast<uint8_t>((pixel[2 - channel] * opacity +
                    255 * (255 - opacity) + 127) / 255);
        }
    }
    return image;
}

struct EncodeBuffer {
    std::string bytes;
    bool failed = false;
};

void CheckPixels(uint32_t width, uint32_t height, uint64_t max_pixels) {
    if (width == 0 || height == 0)
        throw ApiError(422, "image_decode_failed", "Image dimensions must be positive.");
    if (static_cast<uint64_t>(width) * height > max_pixels)
        throw ApiError(422, "image_too_large", "Decoded image exceeds " + std::to_string(max_pixels) + " pixels.");
}

#if defined(LW_HTTP_HAS_WEBP)
BgrImage DecodeWebp(ByteView input, uint64_t max_pixels) {
    int width = 0, height = 0;
    if (!WebPGetInfo(input.data, input.size, &width, &height))
        throw ApiError(422, "image_decode_failed", "Unable to decode the WebP image.");
    const auto w = static_cast<uint32_t>(width), h = static_cast<uint32_t>(height);
    CheckPixels(w, h, max_pixels);
    std::vector<uint8_t> rgba(static_cast<size_t>(w) * h * 4);
    if (!WebPDecodeRGBAInto(input.data, input.size, rgba.data(), rgba.size(), width * 4))
        throw ApiError(422, "image_decode_failed", "Unable to decode the WebP image.");
    return ToBgr(rgba.data(), w, h, ExifOrientation(input), true);
}
#endif

#if defined(LW_HTTP_HAS_TIFF)
struct TiffInput {
    ByteView bytes;
    size_t pos;
};

tmsize_t TiffRead(thandle_t context, void* output, tmsize_t size) {
    auto& stream = *static_cast<TiffInput*>(context);
    if (size < 0 || stream.pos > stream.bytes.size) return 0;
    const auto count = std::min(stream.bytes.size - stream.pos, static_cast<size_t>(size));
    if (count != 0) std::memcpy(output, stream.bytes.data + stream.pos, count);
    stream.pos += count;
    return static_cast<tmsize_t>(count);
}

toff_t TiffSeek(thandle_t context, toff_t offset, int origin) {
    auto& stream = *static_cast<TiffInput*>(context);
    const toff_t base = origin == SEEK_SET ? 0 : origin == SEEK_CUR ? stream.pos : stream.bytes.size;
    if (origin != SEEK_SET && origin != SEEK_CUR && origin != SEEK_END) return static_cast<toff_t>(-1);
    toff_t position = base + offset;
    if (position > stream.bytes.size) return static_cast<toff_t>(-1);
    stream.pos = static_cast<size_t>(position);
    return position;
}

BgrImage DecodeTiff(ByteView input, uint64_t max_pixels) {
    TiffInput stream{input, 0};
    const std::unique_ptr<TIFF, decltype(&TIFFClose)> image(TIFFClientOpen("upload", "rm", &stream,
        TiffRead, [](thandle_t, void*, tmsize_t) -> tmsize_t { return 0; }, TiffSeek,
        [](thandle_t) -> int { return 0; },
        [](thandle_t context) -> toff_t { return static_cast<TiffInput*>(context)->bytes.size; },
        [](thandle_t, void**, toff_t*) -> int { return 0; },
        [](thandle_t, void*, toff_t) {}), TIFFClose);
    uint32_t width = 0, height = 0;
    uint16_t orientation = ORIENTATION_TOPLEFT;
    if (!image || !TIFFGetField(image.get(), TIFFTAG_IMAGEWIDTH, &width) ||
        !TIFFGetField(image.get(), TIFFTAG_IMAGELENGTH, &height))
        throw ApiError(422, "image_decode_failed", "Unable to decode the TIFF image.");
    CheckPixels(width, height, max_pixels);
    TIFFGetFieldDefaulted(image.get(), TIFFTAG_ORIENTATION, &orientation);
    if (orientation < 1 || orientation > 8) orientation = ORIENTATION_TOPLEFT;
    const size_t count = static_cast<size_t>(width) * height;
    std::vector<uint32_t> rgba(count);
    if (!TIFFSetField(image.get(), TIFFTAG_ORIENTATION, ORIENTATION_TOPLEFT) ||
        !TIFFReadRGBAImageOriented(image.get(), width, height, rgba.data(), ORIENTATION_TOPLEFT, 1))
        throw ApiError(422, "image_decode_failed", "Unable to decode the TIFF image.");
    std::vector<uint8_t> rgb(count * 3);
    for (size_t i = 0; i < count; ++i) {
        const uint32_t pixel = rgba[i];
        const uint32_t white = 255 - TIFFGetA(pixel);
        rgb[3 * i] = static_cast<uint8_t>(std::min(255u, TIFFGetR(pixel) + white));
        rgb[3 * i + 1] = static_cast<uint8_t>(std::min(255u, TIFFGetG(pixel) + white));
        rgb[3 * i + 2] = static_cast<uint8_t>(std::min(255u, TIFFGetB(pixel) + white));
    }
    return ToBgr(rgb.data(), width, height, orientation, false);
}
#endif

#if defined(_WIN32)
struct ComScope {
    HRESULT result = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    ~ComScope() { if (SUCCEEDED(result)) CoUninitialize(); }
};

template <typename T>
struct ComHandle {
    T* value = nullptr;
    ~ComHandle() { if (value) value->Release(); }
    T* operator->() const { return value; }
};

BgrImage DecodeWic(ByteView input, uint64_t max_pixels) {
    ComScope apartment;
    if (FAILED(apartment.result) && apartment.result != RPC_E_CHANGED_MODE)
        throw std::runtime_error("Unable to initialize Windows Imaging Component.");
    ComHandle<IWICImagingFactory> factory;
    ComHandle<IWICStream> stream;
    ComHandle<IWICBitmapDecoder> decoder;
    ComHandle<IWICBitmapFrameDecode> frame;
    ComHandle<IWICFormatConverter> converter;
    UINT width = 0, height = 0;
    const ApiError failure(422, "image_decode_failed", "No installed image decoder could read the upload.");
    if (FAILED(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER,
                               IID_PPV_ARGS(&factory.value))) ||
        FAILED(factory->CreateStream(&stream.value)) ||
        FAILED(stream->InitializeFromMemory(const_cast<uint8_t*>(input.data), static_cast<DWORD>(input.size))) ||
        FAILED(factory->CreateDecoderFromStream(stream.value, nullptr, WICDecodeMetadataCacheOnDemand,
                                                &decoder.value)) ||
        FAILED(decoder->GetFrame(0, &frame.value)) ||
        FAILED(frame->GetSize(&width, &height))) throw failure;
    CheckPixels(width, height, max_pixels);
    std::vector<uint8_t> rgba(static_cast<size_t>(width) * height * 4);
    if (FAILED(factory->CreateFormatConverter(&converter.value)) ||
        FAILED(converter->Initialize(frame.value, GUID_WICPixelFormat32bppRGBA, WICBitmapDitherTypeNone,
                                    nullptr, 0.0, WICBitmapPaletteTypeCustom)) ||
        FAILED(converter->CopyPixels(nullptr, width * 4, static_cast<UINT>(rgba.size()), rgba.data()))) throw failure;
    return ToBgr(rgba.data(), width, height, ExifOrientation(input), true);
}
#endif

void WriteEncoded(void* context, void* data, int count) {
    auto& output = *static_cast<EncodeBuffer*>(context);
    if (output.failed) return;
    try {
        output.bytes.append(static_cast<const char*>(data), static_cast<size_t>(count));
    } catch (...) {
        output.failed = true;
    }
}

}  // namespace

BgrImage DecodeUpload(const std::string& bytes, uint64_t max_pixels) {
    if (bytes.size() > kMaxUploadBytes || bytes.size() > INT_MAX)
        throw ApiError(413, "payload_too_large", "Request body is too large.");
    if (bytes.compare(0, 2, "P6") == 0) {
        try {
            return DecodeP6Ppm(bytes, max_pixels);
        } catch (const ApiError& e) {
            if (e.code() == "image_too_large") throw ApiError(422, e.code(), e.what());
            throw ApiError(422, "image_decode_failed", e.what());
        }
    }
    const ByteView input{reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size()};
    const bool webp = bytes.compare(0, 4, "RIFF") == 0 && bytes.size() >= 12 &&
        bytes.compare(8, 4, "WEBP") == 0;
    const bool tiff = bytes.size() >= 8 && (bytes.compare(0, 2, "II") == 0 || bytes.compare(0, 2, "MM") == 0);
#if defined(LW_HTTP_HAS_WEBP)
    if (webp) return DecodeWebp(input, max_pixels);
#endif
#if defined(LW_HTTP_HAS_TIFF)
    if (tiff) return DecodeTiff(input, max_pixels);
#endif
#if defined(_WIN32)
    if (webp || tiff) return DecodeWic(input, max_pixels);
#else
    if (webp || tiff) throw ApiError(422, "image_decode_failed", "This build has no decoder for the uploaded image.");
#endif
    int width = 0, height = 0, channels = 0;
    if (!stbi_info_from_memory(input.data, static_cast<int>(input.size), &width, &height, &channels) ||
        width <= 0 || height <= 0)
        throw ApiError(422, "image_decode_failed", "Unable to decode the uploaded image.");
    CheckPixels(static_cast<uint32_t>(width), static_cast<uint32_t>(height), max_pixels);
    const std::unique_ptr<uint8_t, decltype(&stbi_image_free)> rgb(
        stbi_load_from_memory(input.data, static_cast<int>(input.size), &width, &height,
                              &channels, STBI_rgb_alpha), stbi_image_free);
    if (!rgb) throw ApiError(422, "image_decode_failed", "Unable to decode the uploaded image.");
    return ToBgr(rgb.get(), static_cast<uint32_t>(width), static_cast<uint32_t>(height),
                 ExifOrientation(input), true);
}

std::string EncodeUpload(const BgrImage& image, bool png) {
    std::vector<uint8_t> rgb = image.pixels;
    for (size_t i = 0; i < rgb.size(); i += 3) std::swap(rgb[i], rgb[i + 2]);
    EncodeBuffer output;
    const auto width = static_cast<int>(image.width), height = static_cast<int>(image.height);
    const int ok = png ? stbi_write_png_to_func(WriteEncoded, &output, width, height, 3, rgb.data(), width * 3)
                       : stbi_write_jpg_to_func(WriteEncoded, &output, width, height, 3, rgb.data(), 90);
    if (!ok || output.failed) throw std::runtime_error("Image encoding failed.");
    return output.bytes;
}

}  // namespace lw_http
