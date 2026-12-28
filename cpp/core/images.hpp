// Load source photos and publish encoded images and measured JSON.
#pragma once

// Mac photo IO shared by lighting and texture stages. Decode the encoded samples
// directly: applying the monitor's colour profile changes linear measurements.
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#include <CommonCrypto/CommonDigest.h>
#include <jpeglib.h>
#include <png.h>
#include <csetjmp>
#include <cstring>
#include <filesystem>
#include <vector>
#include "core.h"

namespace skin {
using Path = std::filesystem::path;
using Bytes = std::vector<unsigned char>;

NSData *read_data(const Path &path);

NSDictionary *json(const Path &path);

Path input_path(const Path &home, NSString *name);

NSDictionary *photos(const Path &home);

void decode_jpeg(NSData *data, unsigned char *out, int width, int height, int channels);

void decode_png(NSData *data, unsigned char *out, int width, int height, int channels);

Bytes image(const Path &path, int width, int height, int channels = 3);

NSData *encode_jpeg(int width, int height, const unsigned char *rgb);

NSData *encode_png(int width, int height, const unsigned char *rgb);

void save(const Path &path, int width, int height, const unsigned char *rgb);
} // namespace skin
