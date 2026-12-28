// Validate recorded asset requests and conformation replies.
#include "conformation.hpp"

namespace wear {
NSString *sha(NSData *data) {
    require(data.length <= UINT32_MAX, "wear payload too large");
    uint8_t digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(data.bytes, CC_LONG(data.length), digest);
    char text[65];
    for (int i = 0; i < 32; ++i)
        std::snprintf(text + 2 * i, 3, "%02x", digest[i]);
    return @(text);
}

void write(const fs::path &file, NSData *data) {
    if (!data || ![data writeToFile:@(file.c_str()) atomically:YES])
        throw std::runtime_error("cannot publish " + file.string());
}

void save(const fs::path &file, NSDictionary *doc) {
    require([NSJSONSerialization isValidJSONObject:doc], "invalid wear JSON");
    write(file, [NSJSONSerialization dataWithJSONObject:doc options:NSJSONWritingSortedKeys error:nullptr]);
}

template <class T> NSData *bytes(const std::vector<T> &p) {
    return [NSData dataWithBytesNoCopy:const_cast<T *>(p.data()) length:p.size() * sizeof(T) freeWhenDone:NO];
}

F positions(NSData *data, size_t count) {
    require(count && data.length == count * sizeof(float), "wrong exported position count");
    F points(count);
    std::memcpy(points.data(), data.bytes, data.length);
    require(std::all_of(points.begin(), points.end(), [](float v) { return std::isfinite(v); }),
            "nonfinite exported position");
    return points;
}

NSDictionary *body(NSDictionary *recipe, NSArray *available, NSString *preset) {
    auto ask = dict(recipe[@"body"]);
    auto known = [NSMutableSet set];
    auto constraints = [NSMutableArray array];
    for (NSString *name in available) {
        require([name isKindOfClass:NSString.class] && name.length, "missing body measurement name");
        NSString *key = [name.lowercaseString stringByReplacingOccurrencesOfString:@" " withString:@"_"];
        require(![known containsObject:key], "duplicate body constraint");
        [known addObject:key];
        if (ask[key])
            [constraints addObject:@{@"name" : name, @"active" : @YES, @"target" : @(num(ask[key]))}];
        else
            [constraints addObject:@{@"name" : name, @"active" : @NO}];
    }
    for (NSString *key in ask)
        if (![known containsObject:key])
            throw std::runtime_error("unknown body constraint: " + std::string(key.UTF8String));

    auto skin = recipe[@"skin"] ? dict(recipe[@"skin"]) : @{};
    double texture = num(skin[@"number"] ?: @0);
    require(texture >= 0 && texture <= INT_MAX && texture == std::floor(texture),
            "invalid skin texture number");
    return @{
        @"preset" : [@"/MetaHumanCharacter/Optional/Presets/" stringByAppendingString:preset],
        @"constraints" : constraints,
        @"skin" : @{
            @"u" : @(num(skin[@"u"] ?: @0.1)),
            @"v" : @(num(skin[@"v"] ?: @0.2)),
            @"face_texture_index" : @(int(texture)),
            @"roughness" : @(num(skin[@"roughness"] ?: @1.0))
        },
        @"sequence" : @[
            @"new_character", @"commit_body_constraints", @"copy_preset_coefficients", @"commit_face",
            @"export_head", @"export_body", @"commit_skin", @"save"
        ]
    };
}

NSDictionary *conform(NSString *asset, int turn, NSString *digest) {
    return @{
        @"wanted" : [asset stringByAppendingString:@"/Wanted"],
        @"positions" : [NSString stringWithFormat:@"asked_%d.bin", turn],
        @"sha256" : digest,
        @"vertices" : @(skin_count),
        @"material" : @0,
        @"compact" : @YES,
        @"recompute_normals" : @YES,
        @"recompute_tangents" : @NO,
        @"match_vertices_by_u_vs" : @YES,
        @"use_eye_meshes" : @NO,
        @"use_teeth_mesh" : @NO,
        @"isolate_head_from_body" : @YES,
        @"alignment" : @"NONE",
        @"sequence" : @[
            @"export_head", @"replace_skin_vertices", @"remove_non_skin_triangles", @"compact",
            @"make_static_mesh", @"import_template", @"commit_face", @"export_head"
        ]
    };
}

Replay::Replay(const StageContext &ctx, NSString *preset)
    : dir(ctx.home / "shape" / "wear_replay"), who(@(ctx.id.c_str())),
      manifest(skin::json(dir / "manifest.json")) {
    auto folder = std::getenv("LIKENESS_TRACE");
    require(folder && *folder, "missing trace directory");
    trace = folder;
    asset = [@"/Game/" stringByAppendingString:who];
    require(num(manifest[@"version"]) == 1 && [manifest[@"character"] isEqual:who] &&
                [manifest[@"preset"] isEqual:preset],
            "wrong wear replay identity");
}

void Replay::verify_input(const fs::path &file) const {
    NSString *digest = dict(manifest[@"inputs"])[@(file.filename().c_str())];
    require([digest isEqual:sha(skin::read_data(file))], "stale wear replay input");
}

NSDictionary *Replay::exchange(NSString *op, int turn, NSDictionary *payload) {
    NSString *key = [NSString stringWithFormat:@"%@.%@.%d", who, op, turn];
    NSDictionary *request = @{
        @"version" : @1,
        @"request_id" : key,
        @"operation" : op,
        @"turn" : @(turn),
        @"character" : who,
        @"person" : [asset stringByAppendingString:@"/Person"],
        @"mesh" : [asset stringByAppendingString:@"/Mesh"],
        @"lod" : @"SOURCE_MODEL_0",
        @"coordinates" : @"xyz-f32-le-cm",
        @"parameters" : payload
    };
    [requests addObject:request];
    NSDictionary *reply = dict(dict(manifest[@"responses"])[key]);
    require([reply[@"request_id"] isEqual:key] && [reply[@"status"] isEqual:@"ok"],
            "wear replay failed or mismatched response");
    return dict(reply[@"files"]);
}

F Replay::read(NSDictionary *files, NSString *name, size_t n) const {
    auto data = skin::read_data(dir / name.UTF8String);
    require([files[name] isEqual:sha(data)], "wear replay mesh hash mismatch");
    return positions(data, n);
}

std::pair<F, F> Replay::prepare(NSDictionary *recipe, NSString *preset, size_t head, size_t torso) {
    auto p = body(recipe, array(manifest[@"available_constraints"]), preset);
    auto files = exchange(@"body", 0, p);
    return {read(files, @"preset.bin", head), read(files, @"body.bin", torso)};
}

F Replay::take(int turn, const F &asked, size_t n) {
    auto data = bytes(asked);
    auto parameters = conform(asset, turn, sha(data));
    auto files = exchange(@"shape", turn, parameters);
    NSString *name = parameters[@"positions"];
    require([files[name] isEqual:parameters[@"sha256"]], "wear replay request differs from capture");
    write(trace / name.UTF8String, data);
    return read(files, [NSString stringWithFormat:@"worn_%d.bin", turn], n);
}

void Replay::verify(int turn, const F &now) {
    auto files = exchange(
        @"reload", turn,
        @{@"sequence" : @[ @"save", @"reload", @"export_head" ]});
    F loaded = read(files, [NSString stringWithFormat:@"reload_%d.bin", turn], now.size());
    require(loaded == now, "wear replay reloaded geometry changed");
}
template NSData *bytes(const F &);
template NSData *bytes(const Bytes &);
} // namespace wear
