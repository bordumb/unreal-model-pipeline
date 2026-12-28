// Load and run local ONNX face models.
#pragma once
#include "app/stage.h"
#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <vector>

// A system distribution wraps the upstream C++ helpers with namespace macros.
// Only the versioned public C API is used to talk to the standalone library.
#define ORT_API_MANUAL_INIT
#define UE_ORT_NAMESPACE_BEGIN
#define UE_ORT_NAMESPACE_END
#include <onnxruntime_cxx_api.h>
#undef UE_ORT_NAMESPACE_BEGIN
#undef UE_ORT_NAMESPACE_END

namespace photo {
void init_ort();

using Float = std::vector<float>;
using Outputs = std::vector<Ort::Value>;
void tick(const StageContext &ctx, const std::string &op, Clock::time_point t);
struct Network {
    Ort::Session session{nullptr};
    std::string input;
    std::vector<std::string> outputs;
    int edge;
    Network(Ort::Env &env, const std::filesystem::path &dir, const char *model, int edge_, int count,
            int threads);
    Outputs run(Float &data);
    static const float *values(const Ort::Value &out, size_t n);
};
} // namespace photo
