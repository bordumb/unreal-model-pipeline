// Verify the fitted width against synthetic ears, cheeks, hair and a low neck.
#include "../../../src/likeness/diagnostics/jaw/width.hpp"

namespace {
using namespace solve;

void check_width(int scale, int shift, const fs::path &out) {
    int eye = 40 * scale + shift, w = 180 * scale;
    Camera cam{w, w, 100, {}, {}, {1, 0, 0, 0, 1, 0, 0, 0, 1}};
    StageContext ctx{};
    ctx.record = [](const std::string &, const Timing &) {};
    Mesh skin;
    D mean, head;
    // One projected unit is one pixel. The template identifies ear and neck faces separately.
    auto panel = [&](int left, int right, int top, int bottom, V label) {
        int i = int(head.size() / 3);
        for (double y : {eye + top * scale - .5, eye + bottom * scale - .5})
            for (double x : {left * scale - .5, right * scale - .5}) {
                head.insert(head.end(), {x, y, 100.});
                mean.insert(mean.end(), label.begin(), label.end());
            }
        skin.faces.insert(skin.faces.end(), {i, i + 1, i + 2, i + 2, i + 1, i + 3});
    };
    panel(38, 142, -20, 75, {0, 5, 175});
    panel(30, 38, -20, 35, {-8, 0, 175});
    panel(142, 150, -20, 35, {8, 0, 175});
    panel(38, 142, 75, 100, {0, 0, 165});
    Line marks(106);
    marks[0] = {90. * scale, eye + 100. * scale};
    marks[38][1] = eye - 2;
    marks[88][1] = eye + 2;
    for (int i = 1; i <= 32; ++i)
        marks[i] = {(i < 17 ? 40. : 140.) * scale, eye + ((i - 1) % 16) * 6. * scale};
    skin::Bytes field(w * w), photo(3 * w * w, 10);
    for (int y = 0; y < w; ++y) {
        // Opposite width errors in adjacent halves of the cheek cancel only in signed means.
        int row = y - eye;
        bool wide = row >= 35 * scale && row < 45 * scale;
        int left = wide ? 36 : 40;
        int right = wide ? 144 : 140;
        for (int x = left * scale; x < right * scale; ++x) {
            field[y * w + x] = row >= 55 * scale && row < 75 * scale && x < 50 * scale ? 2 : 1;
            std::fill_n(&photo[(y * w + x) * 3], 3, 110);
        }
    }
    write_width(ctx, cam, skin, mean, head, marks, photo, field, out);
    auto bands = dict(skin::json(out / "width.json")[@"bands"]);
    auto ear = dict(bands[@"ear"]), cheek = dict(bands[@"cheek"]), jaw = dict(bands[@"jaw"]);
    require(num(ear[@"bare_vs_photo"][@"rows"]) == 0, "ear mistaken for unobstructed cheek");
    require(num(ear[@"fit_vs_mask"][@"signed_px"]) == 20 * scale, "wrong fitted ear width");
    require(num(ear[@"ear_extension"][@"signed_px"]) == 16 * scale, "ear cut changed");
    require(num(cheek[@"bare_vs_mask"][@"signed_px"]) == 0 &&
                num(cheek[@"bare_vs_mask"][@"absolute_px"]) == 4 * scale,
            "opposing width errors lost");
    require(num(cheek[@"bare_vs_photo"][@"signed_px"]) == -1, "missing RGB half-pixel offsets");
    require(num(jaw[@"hair_rows"]) == 20 * scale && num(jaw[@"fit_vs_photo"][@"rows"]) == 0,
            "hair mistaken for skin");
    require(num(jaw[@"bare_vs_mask"][@"signed_px"]) == 4 * scale, "raw jaw mask lost");
    require(num(bands[@"lower"][@"bare_vs_mask"][@"rows"]) == 0, "neck mistaken for jaw");
    require(fs::file_size(out / "width.png") > 0, "missing width overlay");
}
} // namespace

int main(int argc, char **argv) try {
    @autoreleasepool {
        require(argc == 2, "expected width test output directory");
        check_width(1, 0, fs::path(argv[1]) / "small");
        check_width(2, 23, fs::path(argv[1]) / "shifted");
    }
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "width: %s\n", e.what());
    return 1;
}
