// tests/kernels/cpu/pool_clamp_test.cpp - split_multi_batch's task count fits the 16-bit fields the task counters
// pack (epoch << 32 | tasks << 16 | next index), however the fused_stq_ block re-cuts the parts: the clamp runs
// after it.  CPU only; the batch is only set up, no weights are read.
//
//   pool_clamp_test
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/pool.hpp"

#include <cstdio>
#include <vector>

namespace cpu = basalt::kernels::cpu;

namespace basalt::kernels::cpu {
struct PoolClampTestAccess {
    static int split_multi_batch(ExpertPool& pool, const NativeFmt& f, ExpertJobMulti* jobs, int nb, double& gu_share) {
        return pool.split_multi_batch(f, jobs, nb, gu_share);
    }
    static void set_active(ExpertPool& pool, int n) { pool.active_.store(n, std::memory_order_relaxed); }
    static bool fused_stq(const ExpertPool& pool) { return pool.fused_stq_; }
    static int gu_parts(const ExpertPool& pool) { return pool.fused_gu_parts_; }
    static int d_parts(const ExpertPool& pool) { return pool.fused_d_parts_; }
};
}  // namespace basalt::kernels::cpu

int main() {
    int fails = 0;
    auto check = [&](bool ok, const char* what) {
        if (!ok) { std::printf("FAIL %s\n", what); ++fails; }
    };
    using namespace cpu;
    // the widest STQ shape: gate and up in whole 128-row blocks, every job of the same type and shape
    NativeFmt f;
    f.gu_type = f.d_type = kStqPairTypeBase;   // 192, an STQ pair type
    f.n_ff = kNativeMaxFF;                     // 4096
    f.n_embd = kExl3MaxN;                      // 8192
    f.d_row = 1;
    f.down_off = 4096;                         // gu_share = 4096 / (4096 + 8192) = 1/3
    ExpertPool pool(1);
    std::vector<ExpertJobMulti> jobs(ExpertPool::kMaxSplitMulti);
    for (auto& j : jobs) { j.fmt = &f; j.nt = 1; }
    // an implausibly wide worker count: the parts the tpt formula asks for would overflow the 16-bit task count
    PoolClampTestAccess::set_active(pool, 8191);
    double gu_share = 0.0;
    const int tasks = PoolClampTestAccess::split_multi_batch(pool, f, jobs.data(), ExpertPool::kMaxSplitMulti, gu_share);
    check(PoolClampTestAccess::fused_stq(pool), "the widest STQ shape takes the fused_stq_ batch");
    check(tasks <= 0xffff, "the task count fits the 16-bit field");
    check(ExpertPool::kMaxSplitMulti * (PoolClampTestAccess::gu_parts(pool) + PoolClampTestAccess::d_parts(pool)) == tasks,
          "the parts add up to the task count");
    std::printf(fails == 0 ? "pool_clamp_test: ok\n" : "pool_clamp_test: %d failures\n", fails);
    return fails == 0 ? 0 : 1;
}
