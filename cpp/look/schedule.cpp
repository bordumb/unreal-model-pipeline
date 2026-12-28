// Count requested capture operations and detect changed view settings.
#include "schedule.hpp"

namespace feedback {
NSDictionary *Schedule::settings() const {
    return @{
        @"basis" : @"9be4392 unreal/studio.py (historical cold setup, modeled only)",
        @"setup_tick" : @0,
        @"warmup_idle_ticks" : @[ @1, @2, @3 ],
        @"first_capture_tick" : @4,
        @"default_export_tick" : @30,
        @"last_capture_inclusive" : @YES,
        @"target_format" : @"RTF_RGBA8_SRGB",
        @"capture_source" : @"SCS_FINAL_COLOR_LDR",
        @"capture_every_frame" : @NO,
        @"capture_on_movement" : @NO,
        @"always_persist_rendering_state" : @YES,
        @"console" : @[
            @"r.SkeletalMeshLODBias -3", @"r.ForceLOD 0", @"r.SSS.Quality 1", @"r.SSS.HalfRes 0",
            @"r.ShadowQuality 5", @"r.Shadow.MaxResolution 4096", @"r.Shadow.MaxCSMResolution 4096",
            @"r.Shadow.Virtual.Enable 1", @"r.AntiAliasingMethod 2", @"r.TemporalAASamples 16",
            @"r.TextureStreaming 0"
        ],
        @"post_process" : @{
            @"auto_exposure_method" : @"AEM_MANUAL",
            @"auto_exposure_bias" : @0,
            @"auto_exposure_apply_physical_camera_exposure" : @NO,
            @"tone_curve_amount" : @0,
            @"expand_gamut" : @0,
            @"blue_correction" : @0,
            @"bloom_intensity" : @0,
            @"vignette_intensity" : @0,
            @"motion_blur_amount" : @0,
            @"ambient_occlusion_intensity" : @.35,
            @"ambient_occlusion_radius" : @12,
            @"lens_flare_intensity" : @0
        },
        @"reset_each_view" : @[
            @"blank_map", @"console", @"wall", @"sky", @"mask_if_present", @"lamps", @"character_preview",
            @"posed_mesh_if_present", @"materials", @"camera", @"render_target", @"temporal_history"
        ],
        @"observed_engine_ticks" : NSNull.null,
        @"observed_capture_calls" : NSNull.null
    };
}

NSArray *Schedule::changed(NSDictionary *current, NSDictionary *previous, NSArray *keys) {
    NSMutableArray *out = [NSMutableArray array];
    for (NSString *key in keys) {
        id a = current[key], b = previous[key];
        if ((a || b) && ![a isEqual:b])
            [out addObject:key];
    }
    return out;
}

NSDictionary *Schedule::add(NSDictionary *job, NSArray<NSString *> *order) {
    int last = job[@"wait"] ? [job[@"wait"] intValue] : 30;
    require(last >= 4, "capture must include at least one request");
    int requested = last - 3;
    NSDictionary *byView = job[@"views"];
    NSMutableArray *plans = [NSMutableArray array];
    NSMutableDictionary *latest =
        previousViews ? [previousViews mutableCopy] : [NSMutableDictionary dictionary];
    for (NSString *key in order) {
        NSDictionary *v = byView[key];
        int scale = [v[@"times"] intValue];
        NSArray *size = v[@"size"];
        [plans addObject:@{
            @"view" : key,
            @"export_tick" : @(last),
            @"modeled_capture_calls" : @(requested),
            @"modeled_ticks" : @(int64_t(last) + 1),
            @"render_size" : @[ @([size[0] intValue] * scale), @([size[1] intValue] * scale) ],
            @"rect_lights" : @([v[@"lamps"] count]),
            @"sky_lights" : @6,
            @"has_mask" : @(v[@"mask"] != NSNull.null),
            @"changed_since_same_view" : changed(v, previousViews[key],
                                                 @[
                                                     @"at", @"ahead", @"up", @"zoom", @"size", @"times",
                                                     @"lamps", @"sky", @"middle", @"wall", @"mask"
                                                 ])
        }];
        latest[key] = v;
        views++;
        calls += requested;
        ticks += int64_t(last) + 1;
    }
    auto changes = changed(job, previousJob, @[ @"skin", @"eyes", @"wait", @"hair", @"hairlook" ]);
    previousJob = [job copy];
    previousViews = latest;
    return @{@"modeled_view_count" : @(order.count), @"changed_job_parameters" : changes, @"views" : plans};
}
} // namespace feedback
