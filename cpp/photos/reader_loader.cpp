// Load only the matching native fitter next to the running read worker.
#include "reader_torch.hpp"
#include <dlfcn.h>
#include <stdexcept>
#include <string_view>

namespace reader {
namespace {
using Fit = void (*)(const RegionInput *, float *, RegionFit *);
Fit invoke = nullptr;
} // namespace

void load_fit(const std::filesystem::path &build) {
    namespace fs = std::filesystem;
    auto file = build / "likeness_fit.so";
    if (!file.is_absolute() || !fs::is_regular_file(file) || fs::is_symlink(file))
        throw std::runtime_error("missing or invalid precision reader module next to CLI");
    // The worker has one stage and calls here before it creates threads.
    // Keep the module resident until worker exit, including Torch TLS cleanup.
    void *handle = dlopen(file.c_str(), RTLD_NOW | RTLD_LOCAL | RTLD_FIRST);
    if (!handle)
        throw std::runtime_error(std::string("failed to load precision reader: ") + dlerror());
    using Identity = const char *(*)();
    auto identity = reinterpret_cast<Identity>(dlsym(handle, "ll_fit_identity_v1"));
    auto entry = reinterpret_cast<Fit>(dlsym(handle, "ll_fit_region_v1"));
    const char *version = identity ? identity() : nullptr;
    if (!version || !entry || std::string_view(version) != LL_READER_ABI)
        throw std::runtime_error("precision reader version mismatch. Rebuild the CLI and module together.");
    invoke = entry;
}

RegionFit refine_aten(const RegionInput &in, float *move) {
    if (!invoke)
        throw std::runtime_error("precision reader module unavailable");
    RegionFit result{};
    invoke(&in, move, &result);
    return result;
}
} // namespace reader
