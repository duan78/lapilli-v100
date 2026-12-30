// include/basalt/kernels/func_attr.hpp - the dynamic shared-memory opt-in of a kernel, once per (kernel, device).
//
// A launch family sets its ceiling on every call today, and the driver call is paid every time; the launches that
// share a kernel and a card share one opt-in instead. A later call at or below the ceiling already set is a no-op,
// and a larger one raises it again: the attribute is a ceiling, not a per-launch value, so a kernel launched at two
// widths (a glue kernel at the hidden width and at another) keeps the larger. A failed opt-in is fatal because the
// launch would otherwise fail later as invalid configuration.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdlib>
#include <mutex>
#include <unordered_map>
#include <utility>

#include "basalt/log.hpp"

namespace basalt::kernels {
namespace detail {

struct FuncAttrKey {
    const void* kernel;
    int device;
    bool operator==(const FuncAttrKey& o) const { return kernel == o.kernel && device == o.device; }
};
struct FuncAttrKeyHash {
    std::size_t operator()(const FuncAttrKey& k) const {
        return std::hash<const void*>{}(k.kernel) ^ (std::size_t) (k.device + 1) * 0x9E3779B97F4A7C15ull;
    }
};
inline std::mutex& func_attr_mutex() {
    static std::mutex m;
    return m;
}
inline std::unordered_map<FuncAttrKey, std::size_t, FuncAttrKeyHash>& func_attr_seen() {
    static std::unordered_map<FuncAttrKey, std::size_t, FuncAttrKeyHash> seen;
    return seen;
}

}  // namespace detail

/// Raise `kernel`'s dynamic shared-memory ceiling to `smem` on the current device, the first time and whenever a
/// larger ceiling is asked for. `who` names the call in the fatal line a failed opt-in leaves.
inline void opt_in_smem(const void* kernel, std::size_t smem, const char* who) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        basalt::log::error("basalt", "%s: no current device for the shared-memory opt-in", who);
        std::abort();
    }
    const detail::FuncAttrKey key{kernel, dev};
    std::lock_guard<std::mutex> lk(detail::func_attr_mutex());
    auto& seen = detail::func_attr_seen();
    const auto it = seen.find(key);
    if (it != seen.end() && it->second >= smem) return;
    if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem) != cudaSuccess) {
        basalt::log::error("basalt", "%s: shared-memory opt-in failed: %s", who,
                           cudaGetErrorString(cudaGetLastError()));
        std::abort();
    }
    seen[key] = smem;
}

}  // namespace basalt::kernels
