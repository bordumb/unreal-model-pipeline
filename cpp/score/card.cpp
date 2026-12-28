// Draw score previews and compare scorecards across iterations.
#include "card.hpp"

namespace score {
void resize(photo::Image &im, Grid g) {
    auto pass = [&](bool vertical, int target) {
        int input = vertical ? im.h : im.w;
        if (input == target)
            return;
        int w = vertical ? im.w : target, h = vertical ? target : im.h;
        require(int64_t(w) * h <= INT_MAX / 3, "oversized resized frame");
        B out(size_t(w) * h * 3);
        double scale = double(input) / target, width = std::max(1., scale);
        parallel(target, [&](int j) {
            double center = (j + .5) * scale;
            int first = std::max(0, int(center - width * .5 + .5)),
                end = std::min(input, int(center + width * .5 + .5));
            while (first < end && (first - center + .5) / width <= -.5)
                first++;
            while (end > first && (end - center - .5) / width > .5)
                end--;
            if (end <= first) {
                first = std::clamp(int(center), 0, input - 1);
                end = first + 1;
            }
            int weight = int((1 << 22) / double(end - first) + .5);
            for (int k = 0; k < (vertical ? w : h); k++)
                for (int c = 0; c < 3; c++) {
                    int sum = 1 << 21;
                    for (int a = first; a < end; a++)
                        sum += weight * im.rgb[3 * (vertical ? a * w + k : k * input + a) + c];
                    out[3 * (vertical ? j * w + k : k * w + j) + c] = std::clamp(sum >> 22, 0, 255);
                }
        });
        im.w = w;
        im.h = h;
        im.rgb.swap(out);
    };
    pass(false, g.w);
    pass(true, g.h);
}

void picture(const Path &path, Grid g, const B &photo, const B &render, const B &difference) {
    int height = std::max(28, g.h / 18), width = 3 * g.w + 12;
    require(int64_t(height + g.h) * width * 3 <= INT_MAX, "oversized score image");
    B strip(size_t(width) * height * 4, 20), rgb(size_t(width) * (height + g.h) * 3, 20);
    auto space = CGColorSpaceCreateDeviceRGB();
    auto draw =
        CGBitmapContextCreate(strip.data(), width, height, 8, 4 * width, space, kCGImageAlphaNoneSkipLast);
    CGColorSpaceRelease(space);
    require(draw, "cannot create label bitmap");
    CGContextSetRGBFillColor(draw, 1, 1, 1, 1);
    int k = 0;
    for (NSString *words in @[ @"Reference Image", @"Unreal 5.8", @"Difference, 6 times stronger" ]) {
        for (int size = int(.62 * height); size >= 8; size--) {
            CTFontRef font = CTFontCreateWithName(CFSTR("Helvetica"), size, nullptr);
            NSDictionary *style = @{
                (__bridge NSString *)kCTFontAttributeName : (__bridge id)font,
                (__bridge NSString *)kCTForegroundColorFromContextAttributeName : @YES
            };
            NSAttributedString *text = [[NSAttributedString alloc] initWithString:words attributes:style];
            CTLineRef line = CTLineCreateWithAttributedString((__bridge CFAttributedStringRef)text);
            CGFloat ascent = 0, descent = 0;
            double length = CTLineGetTypographicBounds(line, &ascent, &descent, nullptr);
            bool fits = length <= g.w - 12 || size == 8;
            if (fits) {
                CGContextSaveGState(draw);
                CGContextClipToRect(draw, CGRectMake(k * (g.w + 6), 0, g.w, height));
                CGContextSetTextPosition(draw, k * (g.w + 6) + (g.w - length) / 2,
                                         (height - ascent + descent) / 2);
                CTLineDraw(line, draw);
                CGContextRestoreGState(draw);
            }
            CFRelease(line);
            CFRelease(font);
            if (fits)
                break;
        }
        k++;
    }
    CGContextRelease(draw);
    for (int i = 0; i < width * height; i++)
        std::copy_n(&strip[4 * i], 3, &rgb[3 * i]);
    for (int y = 0; y < g.h; y++) {
        auto dst = rgb.data() + 3 * width * (y + height);
        memcpy(dst, photo.data() + 3 * g.w * y, 3 * g.w);
        memcpy(dst + 3 * (g.w + 6), render.data() + 3 * g.w * y, 3 * g.w);
        for (int x = 0; x < g.w; x++)
            std::fill_n(dst + 6 * (g.w + 6) + 3 * x, 3, difference[y * g.w + x]);
    }
    skin::save(path, width, g.h + height, rgb.data());
}

Card::Card(NSDictionary *doc) {
    NSDictionary *views = doc[@"views"];
    require([views isKindOfClass:NSDictionary.class] && views.count, "scorecard has no views");
    double sum = 0;
    for (NSString *view in [views.allKeys sortedArrayUsingSelector:@selector(compare:)]) {
        NSDictionary *checks = views[view];
        require([checks isKindOfClass:NSDictionary.class] && checks.count, "missing score checks");
        int found = 0;
        for (auto &limit : limits) {
            NSDictionary *row = checks[@(limit.name)];
            if (!row)
                continue;
            require([row isKindOfClass:NSDictionary.class], "invalid score row");
            ++found;
            id v = row[@"value"], state = row[@"ok"];
            if (v == NSNull.null && state == NSNull.null)
                continue;
            require([v isKindOfClass:NSNumber.class] && [state isKindOfClass:NSNumber.class] &&
                        CFGetTypeID((__bridge CFTypeRef)state) == CFBooleanGetTypeID() &&
                        CFGetTypeID((__bridge CFTypeRef)v) != CFBooleanGetTypeID(),
                    "invalid score status");
            double value = [v doubleValue];
            require(std::isfinite(value) && value >= 0, "invalid score value");
            if (![state boolValue])
                ++failed;
            values[{view.UTF8String, limit.name}] = value;
            sum += std::min(value / (limit.value ? limit.value : 20.), 3.);
        }
        require(found == int(checks.count), "unknown score metric");
    }
    require(!values.empty(), "scorecard has no measurements");
    total = sum / values.size();
}

void compare(const StageContext &ctx, const std::vector<Path> &paths) {
    auto start = Clock::now();
    std::vector<Card> cards;
    int best = 0;
    for (auto &p : paths) {
        auto file = std::filesystem::is_directory(p) ? p / "score.json" : p;
        cards.emplace_back(skin::json(file));
        auto &c = cards.back();
        std::printf("%s: %d failed, total %.2f\n", p.filename().c_str(), c.failed, c.total);
        if (std::tie(c.failed, c.total) < std::tie(cards[best].failed, cards[best].total))
            best = int(cards.size()) - 1;
    }
    note(ctx, "compare.load", start);
    start = Clock::now();
    string why;
    bool again = false;
    if (!cards[best].failed)
        why = "every check passes";
    else if (cards.size() < 3) {
        again = true;
        why = "too few runs to tell";
    } else {
        std::set<string> gains;
        for (size_t i = cards.size() - 2; i < cards.size(); i++) {
            auto &before = cards[i - 1].values;
            for (auto &[key, newvalue] : cards[i].values) {
                auto previous = before.find(key);
                if (previous == before.end())
                    continue;
                double old = previous->second;
                auto spec = std::find_if(std::begin(limits), std::end(limits),
                                         [&](auto &limit) { return key.second == limit.name; });
                if (old - newvalue > std::max(.02 * old, 1e-3) && old > .5 * spec->value)
                    gains.insert(key.second + " (" + key.first + ")");
            }
        }
        if (gains.empty())
            why = "two runs in a row improved nothing by more than 2 %";
        else {
            again = true;
            why = "still getting better: ";
            for (auto &s : gains) {
                if (s != *gains.begin())
                    why += ", ";
                why += s;
            }
        }
    }
    std::printf("best: %s. %s: %s\n", paths[best].filename().c_str(), again ? "GO ON" : "STOP", why.c_str());
    note(ctx, "compare.advise", start);
}
} // namespace score
