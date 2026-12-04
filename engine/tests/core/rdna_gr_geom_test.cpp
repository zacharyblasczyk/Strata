// tests/core/rdna_gr_geom_test.cpp - geometry invariants for rdna_gr.cu across compiled geometries.
#include "strata/core/geometry.hpp"
#include "strata/kernels/rdna_gr_geom.hpp"

#include <cstdio>

namespace {
int g_fail = 0;
void check(bool ok, const char* msg) {
    std::printf("  %-64s %s\n", msg, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
}  // namespace

int main() {
    std::printf("rdna_gr_geom_test (%s)\n", strata::core::kGeometryName);
    const auto& cg = strata::core::kCompiledGeometry;
    check(strata::kernels::rdna_gr_geometry_supported(cg.n_embd, cg.hc, cg.hc_lr),
          "compiled geometry satisfies rdna_gr invariants");
    check(strata::kernels::rdna_gr_geometry_supported(2560, 4, 320) && strata::kernels::rdna_gr_lu(320) == 10,
          "Flash-Next (2560, 4, 320) -> LU = 10");
    check(strata::kernels::rdna_gr_geometry_supported(2048, 4, 256) && strata::kernels::rdna_gr_lu(256) == 8,
          "q4_lite (2048, 4, 256) -> LU = 8");
    if (cg.n_embd == 2048 && cg.hc_lr == 256) {
        check(strata::kernels::rdna_gr_lu(cg.hc_lr) == 8 && (cg.n_embd / strata::kernels::kRdnaGrUpCols) == 128,
              "active build (q4_lite) uses LU = 8 and UB = 128");
    } else if (cg.n_embd == 2560 && cg.hc_lr == 320) {
        check(strata::kernels::rdna_gr_lu(cg.hc_lr) == 10 && (cg.n_embd / strata::kernels::kRdnaGrUpCols) == 160,
              "active build (flash_next) uses LU = 10 and UB = 160");
    }
    check(!strata::kernels::rdna_gr_geometry_supported(2048, 2, 256),
          "non-4 hyper-connection count rejected");
    check(!strata::kernels::rdna_gr_geometry_supported(2048, 4, 300),
          "non-multiple-of-32 hc_lr rejected");
    check(strata::kernels::rdna_gr_geometry_supported(1536, 4, 256),
          "1536 (3 * 512) accepted when divisible by 512 and 16");
    check(!strata::kernels::rdna_gr_geometry_supported(1920, 4, 256),
          "non-multiple-of-512 n_embd rejected");
    std::printf(g_fail ? "rdna_gr_geom_test: %d FAILED\n" : "rdna_gr_geom_test: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
