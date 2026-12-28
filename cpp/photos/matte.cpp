// Resolve wispy hair from the measured skin and hair colours at four spatial scales.
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include "matte.hpp"
#include "guard.hpp"
#include "core/images.hpp"
#include "core/masks.hpp"
#include <filesystem>
#ifdef LL_METAL
#import <Metal/Metal.h>
#endif

namespace photo {
namespace {
using namespace std;
using cv::Mat;
using cv::Vec4f;
using skin::Bytes;
using skin::each;
using skin::Floats;

void check(span<const unsigned char> area, int w, int h, double near) {
    require(w > 0 && h > 0 && w <= 16384 && h <= 16384 && area.size() == size_t(w) * h,
            "invalid matte extent");
    require(near > 0 && isfinite(near) && near <= min(w, h), "invalid matte scale");
}

// A 5x5 chamfer transform matches photos/areas and the masks used by skin.
Mat away(const Mat &mask) {
    Mat distance;
    cv::distanceTransform(mask == 0, distance, cv::DIST_L2, 5);
    return distance;
}

struct Fields {
    Mat hair, skin, from_hair, from_skin, none;
    Fields(span<const unsigned char> area, int w, int h, double near, NSDictionary *places) {
        Mat labels(h, w, CV_8U, const_cast<unsigned char *>(area.data()));
        hair = labels == 2;
        skin = labels == 1;
        none = ~(hair | skin) | (skin & (away(labels == 0) < .06 * near));
        if (places.count) {
            // Taking the minimum distance to the union is equivalent to OR-ing six dilations.
            auto face = skin::feature_patch(places, w, h, false);
            auto ears = skin::feature_patch(places, w, h, true);
            none |= away(Mat(h, w, CV_8U, face.data())) < .2 * near;
            none |= Mat(h, w, CV_8U, ears.data()) != 0;
        }
        Mat ids, stats, centers;
        cv::connectedComponentsWithStats(hair, ids, stats, centers, 8, CV_32S, cv::CCL_WU);
        each(w * h, [&](int i) {
            if (hair.data[i] && stats.at<int>(ids.at<int>(i), cv::CC_STAT_AREA) <= near * near)
                hair.data[i] = 0;
        });
        from_hair = away(hair);
        from_skin = away(skin);
    }
};

using float4 = float __attribute__((ext_vector_type(4)));
#define MAT_IN const
#define MAT_OUT
#include "interpolate.inc"
#undef MAT_IN
#undef MAT_OUT

struct Expansion {
    vector<Tap> coords;
    vector<float4> cpu;
    float4 *levels = nullptr;
    int w, h;
#ifdef LL_METAL
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> pipeline, filter;
    id<MTLBuffer> input, taps, output, pixels, scratch;
    vector<Mat> kernels;
#endif

    Expansion(const StageContext &ctx, int w, int h) : coords((w + h) * 4), w(w), h(h) {
        if (ctx.device == 0)
            return;
#ifdef LL_METAL
        require(ctx.device == 1, "unsupported matte backend");
        device = MTLCreateSystemDefaultDevice();
        queue = [device newCommandQueue];
        auto path = skin::Path(ctx.library).parent_path() / "matte.metallib";
        NSError *error = nil;
        auto lib = [device newLibraryWithURL:[NSURL fileURLWithPath:@(path.c_str())] error:&error];
        require(queue && lib, "cannot load matte shader");
        pipeline =
            [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"estimate"] error:&error];
        filter = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"weighted_blur"]
                                                       error:&error];
        taps = [device newBufferWithLength:coords.size() * sizeof(Tap) options:MTLResourceStorageModeShared];
        output = [device newBufferWithLength:size_t(w) * h * 3 * sizeof(float)
                                     options:MTLResourceStorageModeShared];
        require(pipeline && filter && taps && output, "cannot allocate matte pipeline");
#else
        throw runtime_error("unsupported matte backend");
#endif
    }
    // Precompute taps in double precision. Each row includes its level's base address.
    void prepare(const array<cv::Size, 4> &sizes) {
        int offset = 0;
        for (int k = 0; k < 4; ++k) {
            auto size = sizes[k];
            auto axis = [&](int n, int extent, int base, int pitch, int slot) {
                for (int i = 0; i < n; ++i) {
                    float u = clamp(float((i + .5) * extent / n - .5), 0.f, float(extent - 1));
                    int a = int(u), b = min(a + 1, extent - 1);
                    coords[slot + 4 * i + k] = {base + a * pitch, base + b * pitch, u - a};
                }
            };
            axis(w, size.width, 0, 1, 0);
            axis(h, size.height, offset, size.width, 4 * w);
            offset += size.area();
        }
#ifdef LL_METAL
        if (device) {
            kernels.clear();
            size_t bytes = sizeof(float4) * offset;
            if (!input || input.length != bytes)
                input = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            require(input, "cannot allocate colour pyramid");
            levels = (float4 *)input.contents;
            memcpy(taps.contents, coords.data(), taps.length);
            return;
        }
#endif
        cpu.resize(offset);
        levels = cpu.data();
    }

    // All full-size levels form a prefix of the pyramid. Upload the weighted
    // pixels once, then write each result directly into its final level.
    bool queue_blur(const Mat &weighted, double width) {
#ifdef LL_METAL
        if (device) {
            if (kernels.empty()) {
                size_t bytes = size_t(w) * h * sizeof(float4);
                if (!pixels) {
                    pixels = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
                    scratch = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
                }
                require(pixels && scratch && weighted.isContinuous(), "invalid matte blur buffers");
                memcpy(pixels.contents, weighted.data, bytes);
            }
            int count = cvRound(width * 8 + 1) | 1;
            kernels.push_back(cv::getGaussianKernel(count, width, CV_32F));
            return true;
        }
#endif
        return false;
    }

#ifdef LL_METAL
    void blur(id<MTLComputeCommandEncoder> enc, Timing &cost) {
        if (kernels.empty())
            return;
        [enc setComputePipelineState:filter];
        size_t offset = 0;
        size_t tile = min<NSUInteger>(filter.maxTotalThreadsPerThreadgroup, 256);
        for (auto &kernel : kernels) {
            size_t bytes = kernel.total() * sizeof(float);
            [enc setBytes:kernel.data length:bytes atIndex:2];
            for (int axis = 0; axis < 2; ++axis) {
                int shape[] = {w, h, kernel.rows / 2, axis};
                [enc setBuffer:(axis ? scratch : pixels) offset:0 atIndex:0];
                [enc setBuffer:(axis ? input : scratch) offset:(axis ? offset : 0)atIndex:1];
                [enc setBytes:shape length:sizeof(shape) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(w * h, 1, 1) threadsPerThreadgroup:MTLSizeMake(tile, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            cost.upload_bytes += bytes + 8 * sizeof(int);
            offset += pixels.length;
        }
        // The full-resolution levels stayed on the GPU, with only one input upload.
        cost.upload_bytes -= int64_t(offset - pixels.length);
    }
#endif

    void expand(Pyramid p, Floats &dest, Timing &cost) {
#ifdef LL_METAL
        if (device) {
            @autoreleasepool {
                auto job = [queue commandBuffer];
                auto enc = [job computeCommandEncoder];
                require(enc, "matte encoder unavailable");
                cost.upload_bytes += input.length + taps.length + sizeof(Pyramid);
                blur(enc, cost);
                [enc setComputePipelineState:pipeline];
                [enc setBuffer:input offset:0 atIndex:0];
                [enc setBuffer:taps offset:0 atIndex:1];
                [enc setBuffer:output offset:0 atIndex:2];
                [enc setBytes:&p length:sizeof(Pyramid) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(w * h, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
                [job commit];
                [job waitUntilCompleted];
                require(job.status == MTLCommandBufferStatusCompleted, "matte GPU dispatch failed");
                cost.gpu_ns += int64_t((job.GPUEndTime - job.GPUStartTime) * 1e9);
                cost.download_bytes += output.length;
                memcpy(dest.data(), output.contents, output.length);
            }
            return;
        }
#endif
        skin::blocks(w * h, [&](int start) {
            for (int i = start; i < min(w * h, start + 4096); ++i)
                neighbourhood(levels, coords.data(), dest.data(), p, i);
        });
    }
};

struct Neighbourhood {
    Mat weighted;
    Expansion expansion;
    Neighbourhood(const StageContext &ctx, cv::Size size)
        : weighted(size, CV_32FC4), expansion(ctx, size.width, size.height) {}

    // The sum of weighted RGB and its weight travel together through each filter.
    Timing resolve(const Mat &rgb, const Floats &known, double wide, Floats &dest) {
        int n = int(rgb.total());
        vector<array<double, 4>> fallback((n + 4095) / 4096);
        skin::blocks(n, [&](int first) {
            auto &row = fallback[first / 4096];
            for (int i = first; i < min(first + 4096, n); ++i) {
                auto pixel = rgb.at<cv::Vec3f>(i);
                float weight = known[i], padded = weight + 1e-9f;
                auto &value = weighted.at<Vec4f>(i);
                for (int c = 0; c < 3; c++) {
                    value[c] = pixel[c] * weight;
                    row[c] += double(pixel[c] * padded);
                }
                value[3] = weight;
                row[3] += double(padded);
            }
        });
        array<double, 4> widths{wide, 2.5 * wide, 6 * wide, 16 * wide};
        array<cv::Size, 4> sizes;
        array<int, 4> factors;
        for (int k = 0; k < 4; k++) {
            factors[k] = max(1, int(widths[k] / 6));
            sizes[k] =
                cv::Size(cvRound(rgb.cols / double(factors[k])), cvRound(rgb.rows / double(factors[k])));
            require(!sizes[k].empty(), "matte scale exceeds photo");
        }
        expansion.prepare(sizes);
        Timing cost{};
        int offset = 0;
        // Coarse levels are already tiny after area reduction. Full-resolution
        // filtering stays on the GPU until the expansion is complete.
        for (int k = 0; k < 4; k++) {
            int factor = factors[k];
            Mat small, sums(sizes[k], CV_32FC4, expansion.levels + offset);
            if (factor == 1)
                small = weighted;
            else
                cv::resize(weighted, small, {}, 1. / factor, 1. / factor, cv::INTER_AREA);
            if (factor != 1 || !expansion.queue_blur(small, widths[k]))
                cv::GaussianBlur(small, sums, {}, widths[k] / factor);
            require(sums.data == reinterpret_cast<unsigned char *>(expansion.levels + offset),
                    "matte pyramid size changed");
            offset += sizes[k].area();
        }
        array<double, 4> total{};
        for (const auto &row : fallback)
            for (int c = 0; c < 4; c++)
                total[c] += row[c];
        Pyramid p{rgb.cols};
        for (int c = 0; c < 3; c++)
            p.mean[c] = float(total[c] / total[3]);
        expansion.expand(p, dest, cost);
        return cost;
    }
};

void finish(const Fields &fields, Floats &cover, double near, const Mat &lids) {
    Mat smooth;
    cv::GaussianBlur(Mat(fields.hair.size(), CV_32F, cover.data()), smooth, {}, .12 * near);
    each(int(cover.size()), [&](int i) {
        bool hair = fields.hair.data[i];
        double far = fields.from_hair.at<float>(i) / near, depth = fields.from_skin.at<float>(i) / near;
        float edge = clamp(1.5f * (cover[i] - smooth.at<float>(i)), 0.f, cover[i]);
        double solid = cover[i] * (1 - skin::ramp(far, 2, 3));
        double line = edge * (1 - skin::ramp(far, 4.5, 6));
        double value = max({solid, line, hair ? skin::ramp(depth, .5, .9) : 0.});
        if (!hair && !lids.empty())
            value *= eye_taper(lids.ptr<float>()[i], near);
        cover[i] = fields.none.data[i] && !hair ? 0.f : float(value);
    });
}
} // namespace

Matte matte(const StageContext &ctx, span<const double> linear_rgb, span<const unsigned char> area, int w,
            int h, double near, NSDictionary *places, bool protect_eyes) {
    auto start = Clock::now();
    auto record = [&](const char *name, Timing cost = Timing{}) {
        auto stop = Clock::now();
        cost.elapsed_ns = chrono::duration_cast<chrono::nanoseconds>(stop - start).count();
        ctx.record(name, cost);
        start = Clock::now();
    };
    check(area, w, h, near);
    require(linear_rgb.size() == 3 * area.size(), "invalid matte channels");
    int n = w * h;
    Mat rgb;
    Mat(h, w, CV_64FC3, const_cast<double *>(linear_rgb.data())).convertTo(rgb, CV_32FC3);
    cv::GaussianBlur(rgb, rgb, {}, .6);
    Fields fields(area, w, h, near, places);
    Floats known(n), dark(3 * n);
    Bytes use(n);
    each(n, [&](int i) {
        known[i] = float(fields.hair.data[i] && fields.from_skin.at<float>(i) / near > .3);
        use[i] = fields.skin.data[i] && !fields.none.data[i] && fields.from_hair.at<float>(i) / near > .15;
    });
    record("matte.masks");
    Neighbourhood local(ctx, rgb.size());
    record("matte.hair", local.resolve(rgb, known, .6 * near, dark));
    Matte result{Floats(n), Floats(3 * n)};
    for (int round = 0; round < 5; round++) {
        each(n, [&](int i) {
            float visible = 1 - result.cover[i];
            known[i] = use[i] ? powf(visible, 4) : 0;
        });
        auto cost = local.resolve(rgb, known, .5 * near, result.bare);
        each(n, [&](int i) {
            float numerator = 0, denominator = 0;
            for (int c = 0; c < 3; c++) {
                int k = 3 * i + c;
                float direction = dark[k] - result.bare[k];
                numerator += (rgb.ptr<float>()[k] - result.bare[k]) * direction;
                denominator += direction * direction;
            }
            result.cover[i] = clamp(numerator / max(denominator, 1e-5f), 0.f, 1.f);
        });
        record("matte.refine", cost);
    }
    Mat lids;
    if (protect_eyes) {
        lids = margins(w, h, places, false, Mat(h, w, CV_8U, const_cast<unsigned char*>(area.data())));
        record("matte.eye_guard");
    }
    finish(fields, result.cover, near, lids);
    record("matte.strands");
    return result;
}

Bytes clean(span<const unsigned char> area, span<const float> cover, int w, int h, double near) {
    check(area, w, h, near);
    require(cover.size() == area.size(), "invalid coverage extent");
    Mat blurred;
    cv::GaussianBlur(Mat(h, w, CV_32F, const_cast<float *>(cover.data())), blurred, {}, .03 * near);
    Bytes result(area.begin(), area.end());
    each(w * h, [&](int i) {
        if (area[i] == 1 && blurred.at<float>(i) > .1f)
            result[i] = 2;
    });
    return result;
}

void add_silver_cover(const StageContext &ctx, span<const double> linear_rgb, span<const unsigned char> area,
                      int w, int h, double near, NSDictionary *places, span<float> cover) {
    if (ctx.home.empty() || !std::filesystem::is_regular_file(ctx.home / "recipe.json"))
        return;
    NSDictionary *recipe = skin::json(ctx.home / "recipe.json");
    NSDictionary *ht = [recipe[@"hair_traits"] isKindOfClass:NSDictionary.class] ? recipe[@"hair_traits"] : nil;
    NSDictionary *gr = [ht[@"graying"] isKindOfClass:NSDictionary.class] ? ht[@"graying"] : nil;
    double gray_ratio = [gr[@"ratio"] isKindOfClass:NSNumber.class] ? [gr[@"ratio"] doubleValue] : 0.;
    if (!(gray_ratio > 0.))
        return;

    auto start = Clock::now();
    check(area, w, h, near);
    require(linear_rgb.size() == 3 * area.size() && cover.size() == area.size(), "invalid silver matte extent");

    int y_limit = h, ear_top = h, ear_bot = 0;
    NSArray *marks = [places isKindOfClass:NSDictionary.class] ? places[@"marks"][@"at"] : nil;
    if ([marks isKindOfClass:NSArray.class] && marks.count == 106) {
        double eye_y = 0.5 * ([marks[38][1] doubleValue] + [marks[88][1] doubleValue]);
        double chin_y = [marks[0][1] doubleValue];
        y_limit = std::clamp(int(chin_y + 0.05 * (chin_y - eye_y)), 0, h);
    }
    Bytes ears_vec;
    if (places && places.count) {
        ears_vec = skin::feature_patch(places, w, h, true);
        for (int i = 0; i < w * h; ++i)
            if (ears_vec[i]) {
                int y = i / w;
                ear_top = std::min(ear_top, y);
                ear_bot = std::max(ear_bot, y);
            }
        if (ear_top < ear_bot)
            y_limit = std::min(y_limit, std::clamp(int(ear_top + .22 * (ear_bot - ear_top)), 0, h));
    }

    Mat labels(h, w, CV_8U, const_cast<unsigned char *>(area.data()));
    Mat scalp_hair = labels == 2;
    if (y_limit < h)
        scalp_hair.rowRange(y_limit, h).setTo(0);
    Mat h_ids, h_stats, h_centers;
    int h_count = cv::connectedComponentsWithStats(scalp_hair, h_ids, h_stats, h_centers, 8, CV_32S, cv::CCL_WU);
    if (h_count <= 1)
        return;
    each(w * h, [&](int i) {
        if (scalp_hair.data[i] &&
            h_stats.at<int>(h_ids.ptr<int>()[i], cv::CC_STAT_AREA) < std::max(4, int(2.5 * near * near)))
            scalp_hair.data[i] = 0;
    });
    if (!cv::countNonZero(scalp_hair))
        return;

    Mat forbidden = away(labels == 0) < .08 * near;
    if (places && places.count) {
        auto face = skin::feature_patch(places, w, h, false);
        forbidden |= away(Mat(h, w, CV_8U, face.data())) < .38 * near;
        forbidden |= away(Mat(h, w, CV_8U, ears_vec.data())) < .08 * near;
    }
    if (y_limit < h)
        forbidden.rowRange(y_limit, h).setTo(255);

    Mat chroma(h, w, CV_64F), light(h, w, CV_64F), low, texture;
    each(w * h, [&](int i) {
        double r = linear_rgb[3 * i], g = linear_rgb[3 * i + 1], b = linear_rgb[3 * i + 2];
        double l = .21 * r + .72 * g + .07 * b;
        chroma.ptr<double>()[i] = std::abs(r - b) / (.018 + l);
        light.ptr<double>()[i] = std::log(.02 + l);
    });
    cv::GaussianBlur(light, low, {}, near * .098);
    cv::GaussianBlur(cv::abs(light - low), texture, {}, near * .14);
    cv::GaussianBlur(chroma, chroma, {}, near * .09);
    Mat reach = away(scalp_hair);

    Mat donors, total;
    Mat((forbidden == 0) & (labels == 1) & (reach > 1.2 * near) & (reach < 6.5 * near) & (texture < .051))
        .convertTo(donors, CV_64F, 1. / 255);
    int rad = std::max(1, cvRound(3.25 * near));
    cv::Size window(2 * rad + 1, 2 * rad + 1);
    cv::boxFilter(donors, total, -1, window, {-1, -1}, false, cv::BORDER_CONSTANT);
    auto local = [&](const Mat &src) {
        Mat avg;
        cv::boxFilter(src.mul(donors), avg, -1, window, {-1, -1}, false, cv::BORDER_CONSTANT);
        cv::divide(avg, cv::max(total, 1.), avg);
        return avg;
    };
    Mat skin_light = local(light), skin_warmth = local(chroma), peaks;
    cv::GaussianBlur(cv::max(light - skin_light, 0.), peaks, {}, near * .10);
    cv::GaussianBlur(low, low, {}, near * .09);

    Mat score = Mat::zeros(h, w, CV_64F);
    each(w * h, [&](int i) {
        if (forbidden.data[i])
            return;
        double c = chroma.ptr<double>()[i];
        double achromatic = 1. - skin::ramp(c, .28, .94);
        if (total.ptr<double>()[i] < .35 * near * near) {
            score.ptr<double>()[i] = achromatic * skin::ramp(low.ptr<double>()[i], -3.2, -2.0);
            return;
        }
        double warm_drop = skin_warmth.ptr<double>()[i] - c;
        double pk = peaks.ptr<double>()[i];
        double pale = skin::ramp(warm_drop, .09, .46);
        double bright = skin::ramp(pk, .07, .31);
        double fine = skin::ramp(texture.ptr<double>()[i], .048, .115);
        double mixed = skin::ramp(warm_drop, .09, .30) * skin::ramp(pk, .018, .14);
        score.ptr<double>()[i] = std::max(achromatic * std::max({bright, pale, .82 * fine}), mixed);
    });

    Mat cand = (forbidden == 0) & (reach < 4.8 * near) & (texture > .031) & (score > .18);
    Mat c_ids;
    int c_count = cv::connectedComponents(cand, c_ids, 8, CV_32S, cv::CCL_WU);
    std::vector<int> anchors(c_count, 0);
    for (int i = 0; i < w * h; ++i)
        if (scalp_hair.data[i])
            ++anchors[c_ids.ptr<int>()[i]];
    anchors[0] = 0;
    int min_anchor = std::max(2, int(.05 * near * near));

    Mat silver32 = Mat::zeros(h, w, CV_32F);
    each(w * h, [&](int i) {
        int id = c_ids.ptr<int>()[i];
        if (id <= 0 || anchors[id] < min_anchor || forbidden.data[i])
            return;
        double w_s = skin::ramp(score.ptr<double>()[i], .17, .64) *
                     skin::ramp(texture.ptr<double>()[i], .029, .086) *
                     (1. - skin::ramp(double(reach.ptr<float>()[i]) / near, 3.15, 4.8));
        if (ear_top < ear_bot) {
            double ear_h = std::max(near, double(ear_bot - ear_top));
            w_s *= 1. - skin::ramp((double(i / w) - (ear_top - .12 * ear_h)) / (.28 * ear_h), 0., 1.);
        }
        silver32.ptr<float>()[i] = float(w_s);
    });
    cv::GaussianBlur(silver32, silver32, {}, .04 * near);
    each(w * h, [&](int i) {
        if (!forbidden.data[i])
            cover[i] = std::max(cover[i], silver32.ptr<float>()[i]);
    });
    Timing cost{};
    cost.elapsed_ns = chrono::duration_cast<chrono::nanoseconds>(Clock::now() - start).count();
    ctx.record("matte.silver", cost);
}
} // namespace photo
