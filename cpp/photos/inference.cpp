// Load and run local ONNX face models.
#include "inference.hpp"

namespace photo {
void init_ort() {
    auto *api = OrtGetApiBase()->GetApi(ORT_API_VERSION);
    require(api != nullptr, "incompatible ONNX Runtime library");
    Ort::InitApi(api);
    std::cout << "  ONNX Runtime " << OrtGetApiBase()->GetVersionString() << " API " << ORT_API_VERSION
              << "\n";
}

void tick(const StageContext &ctx, const std::string &op, Clock::time_point t) {
    ctx.record("check." + op,
               {std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t).count(), 0, 0, 0});
}

Network::Network(Ort::Env &env, const std::filesystem::path &dir, const char *model, int edge_, int count,
                 int threads)
    : edge(edge_) {
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(threads);
    // SCRFD names both input dimensions "?". Specialise the square
    // detector just like the reference's fixed-shape session.
    if (edge == 640)
        Ort::ThrowOnError(Ort::GetApi().AddFreeDimensionOverrideByName(options, "?", edge));
    options.AddConfigEntry("session.intra_op.allow_spinning", "0");
    auto path = dir / model;
    require(std::filesystem::is_regular_file(path), "missing antelopev2 model");
    session = Ort::Session(env, path.c_str(), options);
    require(session.GetInputCount() == 1 && session.GetOutputCount() == count,
            "unexpected model tensor count");
    Ort::AllocatorWithDefaultOptions alloc;
    input = session.GetInputNameAllocated(0, alloc).get();
    for (int i = 0; i < count; ++i)
        outputs.emplace_back(session.GetOutputNameAllocated(i, alloc).get());
}

Outputs Network::run(Float &data) {
    require(data.size() == 3 * edge * edge, "incorrect model input dimensions");
    int64_t dims[] = {1, 3, edge, edge};
    auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    auto tensor = Ort::Value::CreateTensor<float>(mem, data.data(), data.size(), dims, 4);
    const char *src = input.c_str();
    std::vector<const char *> names;
    for (auto &name : outputs)
        names.push_back(name.c_str());
    return session.Run(Ort::RunOptions{nullptr}, &src, &tensor, 1, names.data(), names.size());
}

const float *Network::values(const Ort::Value &out, size_t n) {
    auto type = out.GetTensorTypeAndShapeInfo();
    require(type.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT && type.GetElementCount() == n,
            "incorrect model output dimensions");
    auto p = out.GetTensorData<float>();
    for (size_t i = 0; i < n; i++)
        require(std::isfinite(p[i]), "invalid model output");
    return p;
}
} // namespace photo
