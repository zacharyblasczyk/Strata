// Compile-time geometry derivation and support predicate for rdna_gr.cu (Wave32 DPP hyper-connection read).
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels {

inline constexpr int kRdnaGrUpCols = 16;

constexpr bool rdna_gr_geometry_supported(int64_t n_embd, int64_t hc, int64_t hc_lr) {
    return hc == 4 && n_embd > 0 && n_embd <= 65536 && (n_embd % (2 * 8 * 32)) == 0 &&
           (n_embd % kRdnaGrUpCols) == 0 && hc_lr > 0 && hc_lr <= 65536 && (hc_lr % 32) == 0 &&
           ((size_t) (n_embd / 2) * 8 * 4 + 8 * 8 * 4) <= 65536 &&
           (2 * (hc_lr + hc + 1)) <= n_embd;
}

constexpr bool rdna_gr_can_fuse_geometry(int64_t n_embd, int64_t hc, int64_t hc_lr) {
    return rdna_gr_geometry_supported(n_embd, hc, hc_lr) &&
           (n_embd / kRdnaGrUpCols) <= ((hc_lr / 16) + 1) * 2 * hc;
}

constexpr int rdna_gr_lu(int64_t hc_lr) {
    return (hc_lr > 0 && (hc_lr % 32) == 0) ? (int) (hc_lr / 32) : 1;
}

}  // namespace strata::kernels
