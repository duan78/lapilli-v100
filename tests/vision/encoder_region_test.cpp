// tests/vision/encoder_region_test.cpp - the loan a region takes from its lender: a room that refuses lends nothing, so
// release() must not give it back; a room that lends but whose attach then fails gives the loan back before returning.
//
// Host only for the refusing room (open stops before any CUDA call); the attach-failure case needs a device and is probed
// for, skipping itself when there is none. The encoder is never staged, so attach fails with "the encoder weights are not
// staged" after cudaMalloc has run.
#include "basalt/vision/encoder_cuda.hpp"
#include "basalt/vision/encoder_region.hpp"

#include <cstdio>
#include <string>

#include <cuda_runtime.h>

using namespace basalt::vision;

namespace {

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "encoder_region_test: %s\n", what);
        ++failures;
    }
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    // a room that refuses: open fails, and release() gives nothing back
    {
        CudaEncoder enc;
        EncoderRegion region;
        int room_calls = 0, give_backs = 0;
        RegionLender lender;
        lender.room = [&](uint64_t, std::string& err) {
            ++room_calls;
            err = "no room";
            return false;
        };
        lender.give_back = [&] { ++give_backs; };
        region.set_lender(lender);
        std::string err;
        check(!region.open(enc, 16, err), "open with a refusing room reported success");
        check(room_calls == 1, "room was not asked once");
        check(region.tokens() == 0, "a refused open left tokens");
        region.release();
        check(give_backs == 0, "release gave back a loan that was never lent");
    }
    // a room that lends but an attach that fails: the loan comes back before open returns false
    if (cudaFree(nullptr) == cudaSuccess) {
        CudaEncoder enc;
        EncoderRegion region;
        int give_backs = 0;
        RegionLender lender;
        lender.room = [](uint64_t, std::string&) { return true; };
        lender.give_back = [&] { ++give_backs; };
        region.set_lender(lender);
        std::string err;
        check(!region.open(enc, 16, err), "open on an unstaged encoder reported success");
        check(err.find("not staged") != std::string::npos, "open failed for the wrong reason");
        check(give_backs == 1, "a failed attach did not give the loan back");
        check(region.tokens() == 0, "a failed attach left tokens");
        region.release();
        check(give_backs == 1, "release gave the loan back twice");
    }
    if (failures) return 1;
    std::puts("encoder region loans passed");
    return 0;
}
