// tests/core/rdna_gr_geom_test.cpp - geometry invariants for rdna_gr.cu across compiled geometries.
#include "strata/core/geometry.hpp"
#include "strata/kernels/rdna_gr_geom.hpp"

#include <cstdio>
#include <cstring>

namespace {
int g_fail = 0;
void check(bool ok, const char* msg) {
    std::printf("  %-68s %s\n", msg, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
}  // namespace

int main() {
    std::printf("rdna_gr_geom_test (%s)\n", strata::core::kGeometryName);
    const auto& cg = strata::core::kCompiledGeometry;
    const bool sup = strata::kernels::rdna_gr_geometry_supported(cg.n_embd, cg.hc, cg.hc_lr);
    const bool fuse = strata::kernels::rdna_gr_can_fuse_geometry(cg.n_embd, cg.hc, cg.hc_lr);

    if (std::strcmp(strata::core::kGeometryName, "q4_big") == 0) {
        check(!sup && !fuse, "compiled geometry (q4_big) rejected for >64 KiB LDS");
    } else if (std::strcmp(strata::core::kGeometryName, "q4_lite") == 0) {
        check(sup && fuse, "compiled geometry (q4_lite) supported and fuseable");
        check(strata::kernels::rdna_gr_lu(cg.hc_lr) == 8 && (cg.n_embd / strata::kernels::kRdnaGrUpCols) == 128,
              "active build (q4_lite) uses LU = 8 and UB = 128");
    } else if (std::strcmp(strata::core::kGeometryName, "flash_next") == 0) {
        check(sup && fuse, "compiled geometry (flash_next) supported and fuseable");
        check(strata::kernels::rdna_gr_lu(cg.hc_lr) == 10 && (cg.n_embd / strata::kernels::kRdnaGrUpCols) == 160,
              "active build (flash_next) uses LU = 10 and UB = 160");
    }

    check(strata::kernels::rdna_gr_geometry_supported(2560, 4, 320) &&
              strata::kernels::rdna_gr_can_fuse_geometry(2560, 4, 320) &&
              strata::kernels::rdna_gr_lu(320) == 10,
          "flash_next (2560, 4, 320) -> supported, fuseable, LU = 10");
    check(strata::kernels::rdna_gr_geometry_supported(2048, 4, 256) &&
              strata::kernels::rdna_gr_can_fuse_geometry(2048, 4, 256) &&
              strata::kernels::rdna_gr_lu(256) == 8,
          "q4_lite (2048, 4, 256) -> supported, fuseable, LU = 8");
    check(!strata::kernels::rdna_gr_geometry_supported(4096, 4, 512) &&
              !strata::kernels::rdna_gr_can_fuse_geometry(4096, 4, 512),
          "q4_big (4096, 4, 512) rejected for >64 KiB LDS (65792 > 65536)");
    check(strata::kernels::rdna_gr_geometry_supported(2560, 4, 256) &&
              !strata::kernels::rdna_gr_can_fuse_geometry(2560, 4, 256),
          "(2560, 4, 256) supported for two-kernel path, rejected for fused (UB=160 > 136)");
    check(!strata::kernels::rdna_gr_geometry_supported(1024, 4, 512),
          "(1024, 4, 512) rejected for scratch aliasing (2*(512+4+1) > 1024)");
    check(!strata::kernels::rdna_gr_geometry_supported(2048, 2, 256),
          "non-4 hyper-connection count rejected");
    check(!strata::kernels::rdna_gr_geometry_supported(2048, 4, 300),
          "non-multiple-of-32 hc_lr rejected");
    check(!strata::kernels::rdna_gr_geometry_supported(1920, 4, 256),
          "non-multiple-of-512 n_embd rejected");

    std::printf(g_fail ? "rdna_gr_geom_test: %d FAILED\n" : "rdna_gr_geom_test: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
