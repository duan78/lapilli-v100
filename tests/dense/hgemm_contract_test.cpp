// tests/dense/hgemm_contract_test.cpp - a contract violation of Hgemm and of the lora kernels reports false with a message
// instead of stopping the process. Host only: every case trips the contract check before any CUDA call, on an Hgemm that
// was never readied (its image is 0) and on lora tables that break the kernel's contract.
#include "dense/hgemm.hpp"
#include "basalt/kernels/lora.hpp"

#include <cstdio>
#include <string>

using namespace basalt::dense;
using namespace basalt::kernels::lora;

namespace {

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "hgemm_contract_test: %s\n", what);
        ++failures;
    }
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    Hgemm hg;   // never readied: x_rows_ / x_cols_ / x_elems_ are 0
    float x[64] = {}, y[64] = {};
    std::string err;
    check(!hg.try_product(nullptr, 8, 64, y, 8, 1, nullptr, 40, nullptr, err) && !err.empty(),
          "try_product on an unreadied image reported success or no message");
    err.clear();
    check(!hg.product(nullptr, 8, 64, y, 8, 1, nullptr, 40, nullptr, err) && !err.empty(),
          "product on an unreadied image reported success or no message");
    err.clear();
    check(!hg.act(x, 1, 64, nullptr, err) && !err.empty(), "act past the image reported success or no message");
    err.clear();
    check(!hg.norm_act(nullptr, nullptr, 1e-6f, 1, 64, nullptr, nullptr, err) && !err.empty(),
          "norm_act past the image reported success or no message");
    err.clear();
    check(!hg.swiglu_act(x, x, nullptr, nullptr, 1, 64, nullptr, err) && !err.empty(),
          "swiglu_act past the image reported success or no message");

    Down d;
    d.n = 1;
    d.id[0] = 0;
    d.a[0] = nullptr;   // the adapter's A is missing
    d.rank[0] = 8;
    err.clear();
    check(!down(d, X::F32, x, 64, 64, 1, nullptr, y, 8, nullptr, err) && !err.empty(),
          "lora::down with a missing A reported success or no message");
    Up u;
    u.n = 1;
    u.id[0] = 0;
    u.nout = 1;
    u.out[0].y = nullptr;   // the output is missing
    u.out[0].ldy = 8;
    u.out[0].n = 8;
    err.clear();
    check(!up(u, 1, nullptr, x, 8, nullptr, err) && !err.empty(), "lora::up with a missing output reported success or no message");
    // the no-work guards are not errors
    err.clear();
    check(down(d, X::F32, x, 64, 64, 0, nullptr, y, 8, nullptr, err) && err.empty(), "lora::down with no rows is not a no-op");
    check(up(u, 0, nullptr, x, 8, nullptr, err) && err.empty(), "lora::up with no rows is not a no-op");
    if (failures) return 1;
    std::puts("hgemm and lora contract violations report false with a message");
    return 0;
}
