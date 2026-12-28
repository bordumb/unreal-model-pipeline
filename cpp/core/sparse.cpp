// Factor and solve sparse systems using Accelerate.
#include "core.h"
#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <memory>
#include <vector>
#include <dispatch/dispatch.h>
#include <thread>

namespace {
struct Factor {
    int n;
    SparseOpaqueFactorization_Double fact;
    ~Factor() { SparseCleanup(fact); }
};
} // namespace
// The elastic energy plus positive diagonal anchors is SPD. Store only the
// lower triangle and keep the numerical factor live across new landmark sets.
extern "C" int ll_factor(int n, int64_t *columns, int *rows, double *values, void **handle) {
    return checked([&] {
        require(n > 0 && columns && rows && values && handle, "invalid sparse matrix");
        SparseMatrixStructure s{};
        s.rowCount = n;
        s.columnCount = n;
        s.blockSize = 1;
        s.columnStarts = reinterpret_cast<long *>(columns);
        s.rowIndices = rows;
        s.attributes.kind = SparseSymmetric;
        s.attributes.triangle = SparseLowerTriangle;
        SparseMatrix_Double m{s, values};
        auto f = std::unique_ptr<Factor>(new Factor{n, SparseFactor(SparseFactorizationCholesky, m)});
        require(f->fact.status == SparseStatusOK, "Cholesky factorisation failed");
        *handle = f.release();
    });
}
extern "C" void ll_release(void *handle) { delete static_cast<Factor *>(handle); }
extern "C" int ll_solve(void *handle, int count, const int *indices, float *dest) {
    return checked([&] {
        require(handle && count > 0 && indices && dest, "invalid sparse solve");
        const auto &f = *static_cast<Factor *>(handle);
        for (int i = 0; i < count; i++)
            require(indices[i] >= 0 && indices[i] < f.n, "invalid response column");
        // One immutable factor, disjoint RHS blocks and explicitly separate
        // workspaces. Bound workers and disable nested BLAS teams on each lane.
        constexpr int batch = 32;
        int blocks = (count - 1) / batch + 1;
        int lanes = std::min({blocks, 8, std::max(1, int(std::thread::hardware_concurrency()))});
        size_t width = std::min(batch, count);
        size_t scratch = f.fact.solveWorkspaceRequiredStatic + width * f.fact.solveWorkspaceRequiredPerRHS;
        std::vector<std::unique_ptr<double[]>> inputs;
        std::vector<std::unique_ptr<std::byte[]>> work;
        for (int i = 0; i < lanes; i++) {
            inputs.emplace_back(new double[width * f.n]);
            work.emplace_back(new std::byte[std::max<size_t>(scratch, 16)]);
        }
        auto solve = [&](int lane) {
            auto run = [&] {
                double *data = inputs[lane].get();
                for (int b = lane; b < blocks; b += lanes) {
                    int j = b * batch, take = std::min(count - j, batch);
                    std::fill_n(data, size_t(f.n) * take, 0.);
                    for (int k = 0; k < take; k++)
                        data[size_t(f.n) * k + indices[j + k]] = 1;
                    DenseMatrix_Double rhs{};
                    rhs.rowCount = f.n;
                    rhs.columnCount = take;
                    rhs.columnStride = f.n;
                    rhs.data = data;
                    SparseSolve(f.fact, rhs, work[lane].get());
                    vDSP_vdpsp(data, 1, dest + size_t(j) * f.n, 1, size_t(f.n) * take);
                }
            };
            if (__builtin_available(macOS 15.0, *)) {
                auto old = BLASGetThreading();
                BLASSetThreading(BLAS_THREADING_SINGLE_THREADED);
                run();
                BLASSetThreading(old);
            } else
                run();
        };
        dispatch_apply_f(lanes, DISPATCH_APPLY_AUTO, &solve,
                         [](void *p, size_t k) { (*static_cast<decltype(solve) *>(p))(int(k)); });
    });
}
