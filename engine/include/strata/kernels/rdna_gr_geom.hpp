// Compile-time geometry derivation and support predicate for rdna_gr.cu (Wave32 DPP hyper-connection read).
#pragma once

#include <cstdint>

namespace strata::kernels {

inline constexpr int kRdnaGrUpCols = 16;

constexpr bool rdna_gr_geometry_supported(int64_t n_embd, int64_t hc, int64_t hc_lr) {
    return hc == 4 && n_embd > 0 && (n_embd % (2 * 8 * 32)) == 0 && (n_embd % kRdnaGrUpCols) == 0 &&
           hc_lr > 0 && (hc_lr % 32) == 0;
}

constexpr int rdna_gr_lu(int64_t hc_lr) {
    return (hc_lr > 0 && (hc_lr % 32) == 0) ? (int) (hc_lr / 32) : 1;
}

}  // namespace strata::kernels
