// tests/core/native_dense_merged_test.cpp - zero-copy merged tensor slicing and MTP layer skipping in NativeDense:
//   1. blk.0.attn_qkv_gate.weight (Q8_0) is exposed in served_names as attn_qkv.weight + attn_gate.weight,
//      priced identically by weight_bytes_for and load, and uploaded byte-for-byte as separate GPU slices;
//   2. blk.0.hc_attn_down_inject.weight (Q8_0) with STRATA_HC_Q8=1 (and STRATA_HC_Q8_INJECT=0) slices the first
//      LR rows into hc_attn_down.weight.hc_q8 and the last HC rows into hc_attn_inject.weight.hc_q8;
//   3. blk.<kCompiledGeometry.n_layers>.* (MTP block) is skipped by served_names, weight_bytes_for, and load.
// Needs a CUDA device for the arena (exits 77 without one).
#include "gguf_fixture.hpp"

#include "strata/core/geometry.hpp"
#include "strata/core/native_dense.hpp"
#include "strata/core/weights.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using strata::core::NativeDense;
using strata::core::WeightTable;

namespace {
int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-88s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

struct TempDir {
    fs::path path;
    TempDir() {
        path = fs::temp_directory_path() /
               ("strata-dense-merged-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

void set_env(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

constexpr uint64_t NE0 = 256;
constexpr uint64_t QKV_ROWS = 6, GATE_ROWS = 4;
constexpr uint64_t LR_ROWS = 4, HC_ROWS = 2;
constexpr uint64_t ROW_Q8_BYTES = NE0 / 32 * 34;

std::vector<fixture::Kv> arch_keys() {
    const auto& c = strata::core::kCompiledGeometry;
    return {fixture::str("general.architecture", "qwen4exp"),
            fixture::u32("qwen4exp.block_count", (uint64_t) c.n_layers + 1),
            fixture::u32("qwen4exp.nextn_predict_layers", 1),
            fixture::u32("qwen4exp.embedding_length", (uint64_t) c.n_embd),
            fixture::u32("qwen4exp.expert_count", (uint64_t) c.n_expert),
            fixture::u32("qwen4exp.expert_used_count", (uint64_t) c.n_expert_used),
            fixture::u32("qwen4exp.attention.head_count", (uint64_t) c.n_head),
            fixture::u32("qwen4exp.attention.head_count_kv", (uint64_t) c.n_head_kv),
            fixture::u32("qwen4exp.ssm.time_step_rank", (uint64_t) c.ssm_v_heads),
            fixture::u32("qwen4exp.ssm.inner_size", (uint64_t) c.ssm_value_dim),
            fixture::u32("qwen4exp.hyper_connection.low_rank", (uint64_t) c.hc_lr),
            fixture::u32("qwen4exp.expert_feed_forward_length", (uint64_t) c.n_ff),
            fixture::u32("qwen4exp.expert_shared_feed_forward_length", (uint64_t) c.n_ff_shexp)};
}

void write_pack(const fs::path& dir) {
    fs::create_directories(dir);
    const uint64_t down_bf16 = NE0 * LR_ROWS * 2;
    const uint64_t inj_bf16 = NE0 * HC_ROWS * 2;
    const uint64_t pool = down_bf16 + inj_bf16;
    std::string idx = "# align 256 pool " + std::to_string(pool) + " tensors 4\n";
    idx += "blk.0.attn_qkv.weight 0 0 0 0 0 0 " + std::to_string(NE0) + " " + std::to_string(QKV_ROWS) +
           " 8 0 32 0 0 0 0 0 0 0\n";
    idx += "blk.0.attn_gate.weight 0 0 0 0 0 0 " + std::to_string(NE0) + " " + std::to_string(GATE_ROWS) +
           " 8 0 32 0 0 0 0 0 0 0\n";
    idx += "blk.0.hc_attn_down.weight 0 4 0 " + std::to_string(down_bf16) + " 0 " + std::to_string(down_bf16) +
           " " + std::to_string(NE0) + " " + std::to_string(LR_ROWS) + " 0 0 0 0 0 0 0 0 0 0\n";
    idx += "blk.0.hc_attn_inject.weight 0 4 " + std::to_string(down_bf16) + " " + std::to_string(inj_bf16) + " " +
           std::to_string(down_bf16) + " " + std::to_string(inj_bf16) + " " + std::to_string(NE0) + " " +
           std::to_string(HC_ROWS) + " 0 0 0 0 0 0 0 0 0 0\n";
    std::ofstream(dir / "index.txt", std::ios::binary) << idx;
    std::vector<char> zeros(pool, 0);
    std::ofstream(dir / "dense.bin", std::ios::binary).write(zeros.data(), (std::streamsize) zeros.size());
}
}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("native_dense_merged_test: no CUDA device, skipped\n");
        return 77;
    }
    set_env("STRATA_HC_Q8", "1");
    set_env("STRATA_HC_Q8_INJECT", "0");
    set_env("STRATA_Q8_INPLACE", "0");
    set_env("STRATA_Q8_PACKED", "0");

    TempDir tmp;
    const fs::path pack = tmp.path / "pack";
    write_pack(pack);
    const std::string shard = (tmp.path / "merged.gguf").string();
    const int64_t mtp_l = strata::core::kCompiledGeometry.n_layers;
    const std::string mtp_q = "blk." + std::to_string(mtp_l) + ".attn_q.weight";
    const std::string mtp_eh = "blk." + std::to_string(mtp_l) + ".nextn.eh_proj.weight";

    fixture::write(shard, arch_keys(),
                   {{"blk.0.attn_qkv_gate.weight", {NE0, QKV_ROWS + GATE_ROWS}, 8, 11},
                    {"blk.0.hc_attn_down_inject.weight", {NE0, LR_ROWS + HC_ROWS}, 8, 22},
                    {mtp_q, {NE0, 4}, 8, 33},
                    {mtp_eh, {NE0, 4}, 8, 44}});

    std::string err;
    std::set<std::string> skip;
    check(NativeDense::served_names({shard}, false, skip, err), "served_names succeeds: " + err);
    check(skip.count("blk.0.attn_qkv.weight") == 1 && skip.count("blk.0.attn_gate.weight") == 1,
          "served_names expands attn_qkv_gate into attn_qkv and attn_gate");
    check(skip.count(mtp_q) == 0 && skip.count(mtp_eh) == 0,
          "served_names skips MTP block tensors (l >= kCompiledGeometry.n_layers)");

    uint64_t pool = 0;
    check(WeightTable::pool_bytes(pack.string(), pool, err, &skip), "pool_bytes succeeds: " + err);
    void* arena = nullptr;
    if (cudaMalloc(&arena, pool ? pool : 256) != cudaSuccess) {
        std::printf("native_dense_merged_test: cudaMalloc failed\n");
        return 1;
    }
    WeightTable wt;
    check(wt.load(pack.string(), arena, pool ? pool : 256, err, &skip), "WeightTable::load succeeds: " + err);

    uint64_t priced = 0;
    check(NativeDense::weight_bytes_for({shard}, wt, false, 0, 1, priced, err), "weight_bytes_for succeeds: " + err);

    NativeDense dense;
    check(dense.load({shard}, wt, err, false, 0, 1), "NativeDense::load succeeds: " + err);
    check(priced == dense.allocated_bytes(),
          "weight_bytes_for matches allocated (" + std::to_string(priced) + " vs " + std::to_string(dense.allocated_bytes()) + ")");
    check(dense.bytes_in(0, 1) == (QKV_ROWS + GATE_ROWS) * ROW_Q8_BYTES, "layer_bytes_[0] accounts for qkv + gate");
    check(dense.tensor_count() == 4, "four device allocations (qkv + gate + hc_attn_down + hc_attn_inject)");

    const auto* qkv_ref = wt.find("blk.0.attn_qkv.weight");
    const auto* gate_ref = wt.find("blk.0.attn_gate.weight");
    check(qkv_ref && qkv_ref->native_data && qkv_ref->native_bytes == QKV_ROWS * ROW_Q8_BYTES, "attn_qkv attached with exact bytes");
    check(gate_ref && gate_ref->native_data && gate_ref->native_bytes == GATE_ROWS * ROW_Q8_BYTES, "attn_gate attached with exact bytes");
    if (qkv_ref && qkv_ref->native_data && gate_ref && gate_ref->native_data) {
        const uint64_t qkv_b = QKV_ROWS * ROW_Q8_BYTES, gate_b = GATE_ROWS * ROW_Q8_BYTES;
        std::vector<uint8_t> got_qkv(qkv_b), got_gate(gate_b);
        cudaMemcpy(got_qkv.data(), qkv_ref->native_data, qkv_b, cudaMemcpyDeviceToHost);
        cudaMemcpy(got_gate.data(), gate_ref->native_data, gate_b, cudaMemcpyDeviceToHost);
        bool ok_qkv = true, ok_gate = true;
        for (size_t i = 0; i < qkv_b; ++i) ok_qkv = ok_qkv && got_qkv[i] == fixture::pattern(11, i);
        for (size_t i = 0; i < gate_b; ++i) ok_gate = ok_gate && got_gate[i] == fixture::pattern(11, qkv_b + i);
        check(ok_qkv, "attn_qkv GPU bytes match first QKV_ROWS rows of attn_qkv_gate.weight");
        check(ok_gate, "attn_gate GPU bytes match trailing GATE_ROWS rows of attn_qkv_gate.weight");
    }

    const auto* down_ref = wt.find("blk.0.hc_attn_down.weight");
    const auto* inj_ref = wt.find("blk.0.hc_attn_inject.weight");
    check(down_ref && down_ref->hc_q8 != nullptr, "hc_attn_down.hc_q8 populated from hc_attn_down_inject");
    check(inj_ref && inj_ref->hc_q8 != nullptr, "hc_attn_inject.hc_q8 populated by default from Q8_0 down_inject");
    if (down_ref && down_ref->hc_q8 && inj_ref && inj_ref->hc_q8) {
        const uint64_t down_b = LR_ROWS * ROW_Q8_BYTES, inj_b = HC_ROWS * ROW_Q8_BYTES;
        std::vector<uint8_t> got_down(down_b), got_inj(inj_b);
        cudaMemcpy(got_down.data(), down_ref->hc_q8, down_b, cudaMemcpyDeviceToHost);
        cudaMemcpy(got_inj.data(), inj_ref->hc_q8, inj_b, cudaMemcpyDeviceToHost);
        bool ok_down = true, ok_inj = true;
        for (size_t i = 0; i < down_b; ++i) ok_down = ok_down && got_down[i] == fixture::pattern(22, i);
        for (size_t i = 0; i < inj_b; ++i) ok_inj = ok_inj && got_inj[i] == fixture::pattern(22, down_b + i);
        check(ok_down, "hc_attn_down.hc_q8 bytes match first LR_ROWS rows");
        check(ok_inj, "hc_attn_inject.hc_q8 bytes match trailing HC_ROWS rows");
    }

    dense.release();
    cudaFree(arena);

    // 4. #4741: merged BF16 (type 30) blk.0.attn_qkv_gate.weight priced and uploaded as two Q8_0 slices
    {
        const fs::path pack_bf16 = tmp.path / "pack_bf16";
        fs::create_directories(pack_bf16);
        const uint64_t bf_bytes = NE0 * (QKV_ROWS + GATE_ROWS) * 2;
        std::string idx = "# align 256 pool " + std::to_string(bf_bytes) + " tensors 2\n";
        idx += "blk.0.attn_qkv.weight 0 4 0 " + std::to_string(NE0 * QKV_ROWS * 2) + " 0 " +
               std::to_string(NE0 * QKV_ROWS * 2) + " " + std::to_string(NE0) + " " + std::to_string(QKV_ROWS) +
               " 0 0 0 0 0 0 0 0 0 0\n";
        idx += "blk.0.attn_gate.weight 0 4 " + std::to_string(NE0 * QKV_ROWS * 2) + " " +
               std::to_string(NE0 * GATE_ROWS * 2) + " " + std::to_string(NE0 * QKV_ROWS * 2) + " " +
               std::to_string(NE0 * GATE_ROWS * 2) + " " + std::to_string(NE0) + " " + std::to_string(GATE_ROWS) +
               " 0 0 0 0 0 0 0 0 0 0\n";
        std::ofstream(pack_bf16 / "index.txt", std::ios::binary) << idx;
        std::vector<char> zeros(bf_bytes, 0);
        std::ofstream(pack_bf16 / "dense.bin", std::ios::binary).write(zeros.data(), (std::streamsize) zeros.size());

        const std::string bf_shard = (tmp.path / "merged_bf16.gguf").string();
        // BF16 encoding of 1.0f is 0x3F80 -> little-endian bytes {0x80, 0x3F}; deterministic raw payload via fixture
        fixture::write(bf_shard, arch_keys(), {{"blk.0.attn_qkv_gate.weight", {NE0, QKV_ROWS + GATE_ROWS}, 30, 7}});
        std::string err4;
        uint64_t pool4 = 0;
        check(WeightTable::pool_bytes(pack_bf16.string(), pool4, err4), "bf16 pool_bytes: " + err4);
        void* arena4 = nullptr;
        if (cudaMalloc(&arena4, pool4 ? pool4 : 256) == cudaSuccess) {
            WeightTable wt4;
            check(wt4.load(pack_bf16.string(), arena4, pool4 ? pool4 : 256, err4), "bf16 WeightTable::load: " + err4);
            uint64_t priced4 = 0;
            check(NativeDense::weight_bytes_for({bf_shard}, wt4, false, 0, 1, priced4, err4),
                  "bf16 weight_bytes_for: " + err4);
            NativeDense dense4;
            check(dense4.load({bf_shard}, wt4, err4, false, 0, 1), "bf16 merged attn_qkv_gate load (#4741): " + err4);
            check(priced4 == dense4.allocated_bytes() &&
                      priced4 == (QKV_ROWS + GATE_ROWS) * ROW_Q8_BYTES,
                  "bf16 merged weight_bytes_for == allocated Q8_0 bytes");
            const auto* qref4 = wt4.find("blk.0.attn_qkv.weight");
            const auto* gref4 = wt4.find("blk.0.attn_gate.weight");
            check(qref4 && qref4->native_data && qref4->native_type == 8 && qref4->native_bytes == QKV_ROWS * ROW_Q8_BYTES,
                  "bf16 merged attn_qkv served as Q8_0");
            check(gref4 && gref4->native_data && gref4->native_type == 8 && gref4->native_bytes == GATE_ROWS * ROW_Q8_BYTES,
                  "bf16 merged attn_gate served as Q8_0");
            dense4.release();
            cudaFree(arena4);
        }
    }

    // 5. Rollback safety: mid-load failure after hc_down_inject_split frees VRAM and resets state for retry
    {
        const fs::path pack5 = tmp.path / "pack5";
        fs::create_directories(pack5);
        const uint64_t b_down = NE0 * LR_ROWS * 2, b_inj = NE0 * HC_ROWS * 2, b_up = NE0 * LR_ROWS * 2;
        const uint64_t pool5 = b_down + b_inj + b_up;
        std::string idx5 = "# align 256 pool " + std::to_string(pool5) + " tensors 5\n";
        idx5 += "blk.0.attn_qkv.weight 0 0 0 0 0 0 " + std::to_string(NE0) + " " + std::to_string(QKV_ROWS) + " 8 0 32 0 0 0 0 0 0 0\n";
        idx5 += "blk.0.attn_gate.weight 0 0 0 0 0 0 " + std::to_string(NE0) + " " + std::to_string(GATE_ROWS) + " 8 0 32 0 0 0 0 0 0 0\n";
        idx5 += "blk.0.hc_attn_down.weight 0 4 0 " + std::to_string(b_down) + " 0 " + std::to_string(b_down) + " " + std::to_string(NE0) + " " + std::to_string(LR_ROWS) + " 0 0 0 0 0 0 0 0 0 0\n";
        idx5 += "blk.0.hc_attn_inject.weight 0 4 " + std::to_string(b_down) + " " + std::to_string(b_inj) + " " + std::to_string(b_down) + " " + std::to_string(b_inj) + " " + std::to_string(NE0) + " " + std::to_string(HC_ROWS) + " 0 0 0 0 0 0 0 0 0 0\n";
        idx5 += "blk.0.hc_attn_up.weight 0 4 " + std::to_string(b_down + b_inj) + " " + std::to_string(b_up) + " " + std::to_string(b_down + b_inj) + " " + std::to_string(b_up) + " " + std::to_string(NE0) + " " + std::to_string(LR_ROWS) + " 0 0 0 0 0 0 0 0 0 0\n";
        std::ofstream(pack5 / "index.txt", std::ios::binary) << idx5;
        std::vector<char> zeros5(pool5, 0);
        std::ofstream(pack5 / "dense.bin", std::ios::binary).write(zeros5.data(), (std::streamsize) zeros5.size());

        std::string err5;
        std::set<std::string> skip5;
        NativeDense::served_names({shard}, false, skip5, err5);
        uint64_t p5 = 0;
        WeightTable::pool_bytes(pack5.string(), p5, err5, &skip5);
        void* arena5 = nullptr;
        if (cudaMalloc(&arena5, p5 ? p5 : 256) == cudaSuccess) {
            WeightTable wt5;
            wt5.load(pack5.string(), arena5, p5 ? p5 : 256, err5, &skip5);
            const std::string bad_hc = (tmp.path / "bad_hc_rollback.gguf").string();
            fixture::write(bad_hc, arch_keys(),
                           {{"blk.0.attn_qkv_gate.weight", {NE0, QKV_ROWS + GATE_ROWS}, 8, 11},
                            {"blk.0.hc_attn_down_inject.weight", {NE0, LR_ROWS + HC_ROWS}, 8, 22},
                            {"blk.0.hc_attn_up.weight", {NE0, 999}, 8, 24}});
            NativeDense dense5;
            check(!dense5.load({bad_hc}, wt5, err5, false, 0, 1),
                  "mid-load hc failure refuses cleanly: " + err5);
            const auto* down5 = wt5.find("blk.0.hc_attn_down.weight");
            const auto* inj5 = wt5.find("blk.0.hc_attn_inject.weight");
            check(dense5.allocated_bytes() == 0 && dense5.tensor_count() == 0,
                  "rollback leaves allocated_bytes == 0 and tensor_count == 0");
            check(down5 && down5->hc_q8 == nullptr && inj5 && inj5->hc_q8 == nullptr,
                  "rollback clears hc_q8 pointers on partial failure");
            check(dense5.load({shard}, wt5, err5, false, 0, 1),
                  "NativeDense can cleanly load() again after rolled-back failure: " + err5);
            dense5.release();
            cudaFree(arena5);
        }
    }

    std::printf(g_fail ? "native_dense_merged_test: %d FAILED\n" : "native_dense_merged_test: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
