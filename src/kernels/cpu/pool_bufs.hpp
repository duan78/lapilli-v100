// src/kernels/cpu/pool_bufs.hpp - ExpertPool's per-expert buffers, shared by pool.cpp and pool_native.cpp.
#pragma once

#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/cpu/pool.hpp"

#include <atomic>
#include <cstdint>

namespace basalt::kernels::cpu {

struct ExpertPool::Exl3PoolBuf {
    Exl3Act g_act[MAXT];
    Exl3Act u_act[MAXT];
    Exl3Act d_act[MAXT];
    // One cache line per row: workers spin on their own row's state while others store theirs.
    alignas(64) std::atomic<uint8_t> g_state[MAXT];   // 0 = idle, 1 = prepping, 2 = ready
    alignas(64) std::atomic<uint8_t> u_state[MAXT];
};

struct alignas(64) ExpertPool::FusedBlocks {
    std::atomic<int> blocks_left{0};
    std::atomic<int> rows_left[kNativeMaxFF / kExl3Had];   // gate and up rows
    std::atomic<int> out_left[kExl3MaxN / kExl3Had];       // down rows
};

}  // namespace basalt::kernels::cpu
