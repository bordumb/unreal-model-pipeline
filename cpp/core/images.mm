// Load source photos and publish encoded images and measured JSON.
#include "images.hpp"
namespace skin {
struct JpegError {
    jpeg_error_mgr base;
    jmp_buf abort;
    static void fail(j_common_ptr c) { std::longjmp(reinterpret_cast<JpegError *>(c->err)->abort, 1); }
    jpeg_error_mgr *init() {
        jpeg_std_error(&base);
        base.error_exit = fail;
        return &base;
    }
};

NSData *read_data(const Path &path) {
    NSData *data = [NSData dataWithContentsOfFile:@(path.c_str())
                                          options:NSDataReadingMappedIfSafe
                                            error:nullptr];
    if (!data.length)
        throw std::runtime_error("cannot read " + path.string());
    return data;
}

NSDictionary *json(const Path &path) {
    id doc = [NSJSONSerialization JSONObjectWithData:read_data(path) options:0 error:nullptr];
    if (![doc isKindOfClass:NSDictionary.class])
        throw std::runtime_error("invalid JSON object in " + path.string());
    return doc;
}

Path input_path(const Path &home, NSString *name) {
    require([name isKindOfClass:NSString.class] && name.length, "missing photo file name");
    Path file(name.fileSystemRepresentation);
    require(file.is_relative() && *file.lexically_normal().begin() != "..", "expected a relative photo path");
    return home / file;
}

NSDictionary *photos(const Path &home) {
    NSDictionary *page = json(home / "measured.json");
    require(page[@"front"], "missing front photo");
    for (NSString *view in page) {
        NSDictionary *item = page[view];
        require([item isKindOfClass:NSDictionary.class], "invalid measured photo");
        Path path = input_path(home, item[@"photo"]);
        NSData *data = read_data(path);
        // Existing measurements store this content identifier.
        unsigned char digest[CC_SHA1_DIGEST_LENGTH];
        require(data.length <= UINT32_MAX, "photo is too large");
        CC_SHA1(data.bytes, CC_LONG(data.length), digest);
        char hex[2 * CC_SHA1_DIGEST_LENGTH + 1];
        for (int i = 0; i < CC_SHA1_DIGEST_LENGTH; i++)
            std::snprintf(hex + 2 * i, 3, "%02x", digest[i]);
        if (![@(hex) isEqualToString:item[@"sha1"]])
            throw std::runtime_error(path.string() + " is not the photo that was measured");
    }
    return page;
}

void decode_jpeg(NSData *data, unsigned char *out, int width, int height, int channels) {
    jpeg_decompress_struct info{};
    JpegError errors;
    info.err = errors.init();
    if (setjmp(errors.abort)) {
        jpeg_destroy_decompress(&info);
        throw std::runtime_error("invalid JPEG photo");
    }
    jpeg_create_decompress(&info);
    jpeg_mem_src(&info, static_cast<const unsigned char *>(data.bytes), data.length);
    jpeg_read_header(&info, TRUE);
    if (info.image_width != unsigned(width) || info.image_height != unsigned(height)) {
        jpeg_destroy_decompress(&info);
        throw std::runtime_error("JPEG dimensions disagree with camera");
    }
    info.out_color_space = channels == 1 ? JCS_GRAYSCALE : JCS_RGB;
    jpeg_start_decompress(&info);
    while (info.output_scanline < info.output_height) {
        auto row = out + info.output_scanline * width * channels;
        jpeg_read_scanlines(&info, &row, 1);
    }
    jpeg_finish_decompress(&info);
    bool warnings = info.err->num_warnings != 0;
    jpeg_destroy_decompress(&info);
    require(!warnings, "damaged JPEG photo");
}

void decode_png(NSData *data, unsigned char *out, int width, int height, int channels) {
    struct Input {
        const unsigned char *next;
        size_t left;
    } input{static_cast<const unsigned char *>(data.bytes), data.length};
    png_structp png = png_create_read_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
    require(png, "cannot create PNG reader");
    png_infop info = png_create_info_struct(png);
    if (!info || setjmp(png_jmpbuf(png))) {
        png_destroy_read_struct(&png, &info, nullptr);
        throw std::runtime_error("invalid PNG or wrong dimensions for camera");
    }
    png_set_read_fn(png, &input, [](png_structp png, png_bytep p, size_t n) {
        auto &in = *static_cast<Input *>(png_get_io_ptr(png));
        if (in.left < n)
            png_error(png, "truncated PNG");
        std::memcpy(p, in.next, n);
        in.next += n;
        in.left -= n;
    });
    png_read_info(png, info);
    if (png_get_image_width(png, info) != unsigned(width) ||
        png_get_image_height(png, info) != unsigned(height))
        png_error(png, "wrong PNG dimensions");
    int type = png_get_color_type(png, info);
    png_set_strip_16(png);
    png_set_strip_alpha(png);
    if (type == PNG_COLOR_TYPE_PALETTE)
        png_set_palette_to_rgb(png);
    if (!(type & PNG_COLOR_MASK_COLOR)) {
        png_set_expand_gray_1_2_4_to_8(png);
        if (channels == 3)
            png_set_gray_to_rgb(png);
    } else if (channels == 1) {
        png_set_rgb_to_gray_fixed(png, 1, 29900, 58700);
    }
    int passes = png_set_interlace_handling(png);
    png_read_update_info(png, info);
    if (png_get_rowbytes(png, info) != size_t(width) * channels)
        png_error(png, "unexpected PNG row layout");
    for (int pass = 0; pass < passes; pass++)
        for (int y = 0; y < height; y++)
            png_read_row(png, out + size_t(y) * width * channels, nullptr);
    png_read_end(png, info);
    png_destroy_read_struct(&png, &info, nullptr);
}

Bytes image(const Path &path, int width, int height, int channels) {
    require(width > 0 && height > 0 && (channels == 1 || channels == 3) &&
                int64_t(width) * height * channels <= INT_MAX,
            "invalid image size");
    NSData *data = read_data(path);
    auto *p = static_cast<const unsigned char *>(data.bytes);
    Bytes pixels(size_t(width) * height * channels);
    if (data.length >= 8 && !png_sig_cmp(p, 0, 8)) {
        decode_png(data, pixels.data(), width, height, channels);
        return pixels;
    }
    require(data.length >= 2 && p[0] == 255 && p[1] == 216, "expected a PNG or JPEG file");
    // Follow EXIF orientation just like the photo reader before sampling.
    auto src = CGImageSourceCreateWithData((__bridge CFDataRef)data, nullptr);
    require(src, "cannot read JPEG metadata");
    NSDictionary *meta = CFBridgingRelease(CGImageSourceCopyPropertiesAtIndex(src, 0, nullptr));
    CFRelease(src);
    int orientation = [meta[(__bridge NSString *)kCGImagePropertyOrientation] intValue];
    int w = orientation >= 5 ? height : width, h = orientation >= 5 ? width : height;
    decode_jpeg(data, pixels.data(), w, h, channels);
    if (orientation <= 1)
        return pixels;
    require(orientation <= 8, "invalid photo orientation");
    Bytes rotated(pixels.size());
    for (int y = 0; y < height; y++)
        for (int x = 0; x < width; x++) {
            int u = orientation >= 5 ? y : x, v = orientation >= 5 ? x : y;
            if (orientation == 2 || orientation == 3 || orientation == 7 || orientation == 8)
                u = w - u - 1;
            if (orientation == 3 || orientation == 4 || orientation == 6 || orientation == 7)
                v = h - v - 1;
            std::memcpy(&rotated[(y * width + x) * channels], &pixels[(v * w + u) * channels], channels);
        }
    return rotated;
}

NSData *encode_jpeg(int width, int height, const unsigned char *rgb) {
    jpeg_compress_struct info{};
    JpegError errors;
    unsigned char *memory = nullptr;
    unsigned long length = 0;
    info.err = errors.init();
    if (setjmp(errors.abort)) {
        jpeg_destroy_compress(&info);
        std::free(memory);
        throw std::runtime_error("JPEG encoding failed");
    }
    jpeg_create_compress(&info);
    jpeg_mem_dest(&info, &memory, &length);
    info.image_width = width;
    info.image_height = height;
    info.input_components = 3;
    info.in_color_space = JCS_RGB;
    jpeg_set_defaults(&info);
    jpeg_set_quality(&info, 95, TRUE);
    jpeg_start_compress(&info, TRUE);
    while (info.next_scanline < info.image_height) {
        auto row = const_cast<unsigned char *>(rgb + info.next_scanline * width * 3);
        jpeg_write_scanlines(&info, &row, 1);
    }
    jpeg_finish_compress(&info);
    jpeg_destroy_compress(&info);
    return [NSData dataWithBytesNoCopy:memory length:length freeWhenDone:YES];
}

NSData *encode_png(int width, int height, const unsigned char *rgb) {
    NSMutableData *data = [NSMutableData data];
    auto png = png_create_write_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
    require(png, "cannot create PNG writer");
    auto info = png_create_info_struct(png);
    if (!info || setjmp(png_jmpbuf(png))) {
        png_destroy_write_struct(&png, &info);
        throw std::runtime_error("PNG encoding failed");
    }
    png_set_write_fn(
        png, (__bridge void *)data,
        [](png_structp png, png_bytep bytes, png_size_t count) {
            [(__bridge NSMutableData *)png_get_io_ptr(png) appendBytes:bytes length:count];
        },
        nullptr);
    png_set_IHDR(png, info, width, height, 8, PNG_COLOR_TYPE_RGB, PNG_INTERLACE_NONE,
                 PNG_COMPRESSION_TYPE_BASE, PNG_FILTER_TYPE_BASE);
    png_set_compression_level(png, 1);
    png_set_filter(png, PNG_FILTER_TYPE_BASE, PNG_FILTER_SUB);
    png_write_info(png, info);
    for (int y = 0; y < height; y++)
        png_write_row(png, rgb + size_t(y) * width * 3);
    png_write_end(png, info);
    png_destroy_write_struct(&png, &info);
    return data;
}

void save(const Path &path, int width, int height, const unsigned char *rgb) {
    require(width > 0 && height > 0 && int64_t(width) * height * 3 <= INT_MAX && rgb, "invalid output size");
    NSData *data =
        path.extension() == ".png" ? encode_png(width, height, rgb) : encode_jpeg(width, height, rgb);
    if (![data writeToFile:@(path.c_str()) atomically:YES])
        throw std::runtime_error("cannot save " + path.string());
}
} // namespace skin
