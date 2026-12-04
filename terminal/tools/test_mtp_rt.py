"""Tests for tools/mtp_rt.py: legacy Flash-Next (2560/640/512) and qwen4exp blk.<N>.* (2048/512/256).

    python -m unittest tools.test_mtp_rt
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
ROOT = TOOLS_DIR.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(TOOLS_DIR))
import mtp_rt  # noqa: E402
from _paths import gguf_lib  # noqa: E402

gguf = gguf_lib()
Q = gguf.GGMLQuantizationType


def _read_dense(rt_dir: Path) -> tuple[dict[str, tuple[str, int, int, int, int]], bytes]:
    idx: dict[str, tuple[str, int, int, int, int]] = {}
    for line in (rt_dir / "dense.txt").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        name, kind, rows, cols, off, nbytes = line.split()
        idx[name] = (kind, int(rows), int(cols), int(off), int(nbytes))
    return idx, (rt_dir / "dense.bin").read_bytes()


def _read_experts_meta(rt_dir: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in (rt_dir / "experts.txt").read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        k, v = line.split(None, 1)
        out[k] = v
    return out


def _bf16_u8(arr_f32: np.ndarray) -> np.ndarray:
    return gguf.quants.quantize(np.ascontiguousarray(arr_f32, dtype=np.float32), Q.BF16)


def _q8_0_u8(arr_f32: np.ndarray) -> np.ndarray:
    return gguf.quants.quantize(np.ascontiguousarray(arr_f32, dtype=np.float32), Q.Q8_0)


def _q4_0_u8(arr_f32: np.ndarray) -> np.ndarray:
    return gguf.quants.quantize(np.ascontiguousarray(arr_f32, dtype=np.float32), Q.Q4_0)


def _add_quant_tensor(w, name: str, raw_u8: np.ndarray, _ggml_shape: list[int], qtype: Q) -> None:
    arr = np.ascontiguousarray(raw_u8)
    w.add_tensor(name, arr, raw_shape=arr.shape, raw_dtype=qtype)


class TestMtpRt(unittest.TestCase):
    def _run_cli(self, gguf_path: Path, out_dir: Path) -> None:
        proc = subprocess.run(
            [sys.executable, str(TOOLS_DIR / "mtp_rt.py"), "--gguf", str(gguf_path), "--out", str(out_dir)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"stdout={proc.stdout}\nstderr={proc.stderr}")

    def test_legacy_flash_next_q2_0_2560_640_512(self) -> None:
        H, FF, NE, HC, LR = 2560, 640, 512, 4, 320
        NH, NKV, HD, IDX_H, IDX_D = 24, 2, 256, 4, 128
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            gguf_path = td_p / "mtp-q2_0.gguf"
            out_dir = td_p / "rt"
            w = gguf.GGUFWriter(gguf_path, "qwen4exp-mtp")

            # Experts: [H, 2*FF, NE] and [FF, H, NE] in Q2_0 (18 bytes per 64 elements)
            gu_raw = np.zeros((NE, 2 * FF, (H // 64) * 18), dtype=np.uint8)
            dn_raw = np.zeros((NE, H, (FF // 64) * 18), dtype=np.uint8)
            gu_raw[0, 0, :18] = np.arange(18, dtype=np.uint8)
            gu_raw[0, FF, :18] = np.arange(20, 38, dtype=np.uint8)
            dn_raw[0, 0, :18] = np.arange(40, 58, dtype=np.uint8)
            gu_raw[NE - 1, 2 * FF - 1, -18:] = np.arange(60, 78, dtype=np.uint8)
            _add_quant_tensor(w, "mtp.layers.0.mlp.experts.gate_up_proj", gu_raw, [H, 2 * FF, NE], Q.Q2_0)
            _add_quant_tensor(w, "mtp.layers.0.mlp.experts.down_proj", dn_raw, [FF, H, NE], Q.Q2_0)

            # Norms (F32 raw Gemma w; mtp_rt adds +1.0)
            norms = {
                "mtp.pre_fc_norm_embedding.weight": np.full((H,), -0.75, dtype=np.float32),
                "mtp.pre_fc_norm_hidden.weight": np.full((HC * H,), -0.25, dtype=np.float32),
                "mtp.hyper_connection_mixer.hc_norm.weight": np.full((HC * H,), 2.5, dtype=np.float32),
                "mtp.layers.0.attn_hyper_connection.hc_norm.weight": np.full((HC * H,), 0.5, dtype=np.float32),
                "mtp.layers.0.mlp_hyper_connection.hc_norm.weight": np.full((HC * H,), 1.5, dtype=np.float32),
                "mtp.layers.0.self_attn.q_norm.weight": np.full((HD,), 2.0, dtype=np.float32),
                "mtp.layers.0.self_attn.k_norm.weight": np.full((HD,), 3.0, dtype=np.float32),
                "mtp.layers.0.self_attn.indexer.q_layernorm.weight": np.full((IDX_D,), 0.125, dtype=np.float32),
                "mtp.layers.0.self_attn.indexer.k_layernorm.weight": np.full((IDX_D,), -0.125, dtype=np.float32),
            }
            for name, arr in norms.items():
                w.add_tensor(name, arr)

            # Dense BF16 tensors
            rng = np.random.default_rng(7)
            fc_emb = rng.normal(0.0, 0.25, size=(H, H)).astype(np.float32)
            bf16_specs = [
                ("mtp.fc_embedding.weight", [H, H], fc_emb),
                ("mtp.fc_hidden.weight", [H, H], np.zeros((H, H), dtype=np.float32)),
                ("mtp.hyper_connection_mixer.input_mix_weight_down.weight", [HC * H, LR], np.zeros((LR, HC * H), dtype=np.float32)),
                ("mtp.hyper_connection_mixer.input_mix_weight_up.weight", [LR, HC * H], np.zeros((HC * H, LR), dtype=np.float32)),
                ("mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight", [HC * H, LR], np.zeros((LR, HC * H), dtype=np.float32)),
                ("mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight", [LR, HC * H], np.zeros((HC * H, LR), dtype=np.float32)),
                ("mtp.layers.0.attn_hyper_connection.block_inject_weight.weight", [HC * H, HC], np.zeros((HC, HC * H), dtype=np.float32)),
                ("mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight", [HC * H, LR], np.zeros((LR, HC * H), dtype=np.float32)),
                ("mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight", [LR, HC * H], np.zeros((HC * H, LR), dtype=np.float32)),
                ("mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight", [HC * H, HC], np.zeros((HC, HC * H), dtype=np.float32)),
                ("mtp.layers.0.mlp.gate.weight", [H, NE], np.zeros((NE, H), dtype=np.float32)),
                ("mtp.layers.0.mlp.shared_expert_gate.weight", [H, 1], np.full((1, H), 0.5, dtype=np.float32)),
                ("mtp.layers.0.mlp.shared_expert.gate_proj.weight", [H, FF], np.zeros((FF, H), dtype=np.float32)),
                ("mtp.layers.0.mlp.shared_expert.up_proj.weight", [H, FF], np.zeros((FF, H), dtype=np.float32)),
                ("mtp.layers.0.mlp.shared_expert.down_proj.weight", [FF, H], np.zeros((H, FF), dtype=np.float32)),
                ("mtp.layers.0.self_attn.q_proj.weight", [H, NH * 2 * HD], np.zeros((NH * 2 * HD, H), dtype=np.float32)),
                ("mtp.layers.0.self_attn.k_proj.weight", [H, NKV * HD], np.zeros((NKV * HD, H), dtype=np.float32)),
                ("mtp.layers.0.self_attn.v_proj.weight", [H, NKV * HD], np.zeros((NKV * HD, H), dtype=np.float32)),
                ("mtp.layers.0.self_attn.o_proj.weight", [NH * HD, H], np.zeros((H, NH * HD), dtype=np.float32)),
                ("mtp.layers.0.self_attn.indexer.index_qk_proj.weight", [H, (IDX_H + 1) * IDX_D], np.zeros(((IDX_H + 1) * IDX_D, H), dtype=np.float32)),
            ]
            for name, gshape, arr in bf16_specs:
                _add_quant_tensor(w, name, _bf16_u8(arr), gshape, Q.BF16)

            w.write_header_to_file()
            w.write_kv_data_to_file()
            w.write_tensors_to_file()
            w.close()

            self._run_cli(gguf_path, out_dir)

            self.assertFalse((out_dir / "experts.txt").exists())
            exp_bin = (out_dir / "experts.bin").read_bytes()
            blob_sz = 3 * (H * FF * 18 // 64)
            self.assertEqual(len(exp_bin), NE * blob_sz)
            self.assertEqual(exp_bin[:blob_sz], mtp_rt.blob_of(gu_raw[0], dn_raw[0], H, FF))
            self.assertEqual(exp_bin[(NE - 1) * blob_sz:], mtp_rt.blob_of(gu_raw[NE - 1], dn_raw[NE - 1], H, FF))

            idx, dense_bin = _read_dense(out_dir)
            self.assertEqual(len(idx), 29)
            for name, (kind, rows, cols, off, nbytes) in idx.items():
                self.assertEqual(off % 256, 0, name)
                self.assertEqual(len(dense_bin[off:off + nbytes]), nbytes)
            # Legacy norms got +1.0
            kind, rows, cols, off, nbytes = idx["pre_fc_norm_embedding.weight"]
            self.assertEqual((kind, rows, cols), ("f32", 1, H))
            got_enorm = np.frombuffer(dense_bin[off:off + nbytes], dtype=np.float32)
            self.assertTrue(np.allclose(got_enorm, 0.25))

            # BF16 -> Q8_0 match
            fc_kind, fc_r, fc_c, fc_off, fc_nb = idx["fc_embedding.weight"]
            self.assertEqual((fc_kind, fc_r, fc_c), ("q8_0", H, H))
            fc_bf16_f32 = gguf.quants.dequantize(_bf16_u8(fc_emb), Q.BF16)
            self.assertEqual(dense_bin[fc_off:fc_off + fc_nb], mtp_rt.q8_0(fc_bf16_f32))

    def test_qwen4_blk40_2048_512_256_q8_0(self) -> None:
        H, FF, NE, HC, LR = 2048, 512, 256, 4, 256
        NH, NKV, HD, IDX_H, IDX_D = 16, 2, 256, 4, 128
        VOCAB = 64
        HC_DIM = HC * H
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            gguf_path = td_p / "mtp-Qwen4-35B-A3B-Q8_0.gguf"
            out_dir = td_p / "rt"
            w = gguf.GGUFWriter(gguf_path, "qwen4exp")
            w.add_uint32("qwen4exp.block_count", 41)
            w.add_uint32("qwen4exp.nextn_predict_layers", 1)
            w.add_uint32("qwen4exp.embedding_length", H)
            w.add_uint32("qwen4exp.expert_feed_forward_length", FF)
            w.add_uint32("qwen4exp.expert_shared_feed_forward_length", FF)
            w.add_uint32("qwen4exp.expert_count", NE)
            w.add_uint32("qwen4exp.hyper_connection.count", HC)
            w.add_uint32("qwen4exp.hyper_connection.low_rank", LR)

            # Main-model globals and trunk blk.0 tensor that MUST be skipped
            _add_quant_tensor(w, "token_embd.weight", np.zeros((VOCAB, (H // 32) * 34), dtype=np.uint8), [H, VOCAB], Q.Q8_0)
            _add_quant_tensor(w, "output.weight", np.zeros((VOCAB, (H // 32) * 34), dtype=np.uint8), [H, VOCAB], Q.Q8_0)
            _add_quant_tensor(w, "blk.0.attn_q.weight", np.zeros((64, (H // 32) * 34), dtype=np.uint8), [H, 64], Q.Q8_0)

            # Experts: split gate/up/down in Q8_0
            gu_row = (H // 32) * 34
            d_row = (FF // 32) * 34
            g_raw = np.zeros((NE, FF, gu_row), dtype=np.uint8)
            u_raw = np.zeros((NE, FF, gu_row), dtype=np.uint8)
            d_raw = np.zeros((NE, H, d_row), dtype=np.uint8)
            g_raw[0, 0, :34] = np.arange(34, dtype=np.uint8)
            u_raw[0, 0, :34] = np.arange(34, 68, dtype=np.uint8)
            d_raw[0, 0, :34] = np.arange(68, 102, dtype=np.uint8)
            g_raw[NE - 1, FF - 1, -34:] = 17
            u_raw[NE - 1, FF - 1, -34:] = 19
            d_raw[NE - 1, H - 1, -34:] = 23
            _add_quant_tensor(w, "blk.40.ffn_gate_exps.weight", g_raw, [H, FF, NE], Q.Q8_0)
            _add_quant_tensor(w, "blk.40.ffn_up_exps.weight", u_raw, [H, FF, NE], Q.Q8_0)
            _add_quant_tensor(w, "blk.40.ffn_down_exps.weight", d_raw, [FF, H, NE], Q.Q8_0)

            # eh_proj in Q8_0: [2*H, H] in GGUF -> (H, 2*H)
            rng = np.random.default_rng(11)
            eh_f32 = rng.normal(0.0, 0.2, size=(H, 2 * H)).astype(np.float32)
            eh_q8 = _q8_0_u8(eh_f32)
            _add_quant_tensor(w, "blk.40.nextn.eh_proj.weight", eh_q8, [2 * H, H], Q.Q8_0)

            # Norms (F32, already 1 + w in qwen4exp GGUF)
            norms = {
                "blk.40.nextn.enorm.weight": np.full((H,), 0.1438, dtype=np.float32),
                "blk.40.nextn.hnorm.weight": np.full((HC_DIM,), 0.6627, dtype=np.float32),
                "blk.40.nextn.hc_head_norm.weight": np.full((HC_DIM,), 4.1807, dtype=np.float32),
                "blk.40.hc_attn_norm.weight": np.full((HC_DIM,), 1.3720, dtype=np.float32),
                "blk.40.hc_ffn_norm.weight": np.full((HC_DIM,), 2.0875, dtype=np.float32),
                "blk.40.attn_q_norm.weight": np.full((HD,), 1.7756, dtype=np.float32),
                "blk.40.attn_k_norm.weight": np.full((HD,), 1.8925, dtype=np.float32),
                "blk.40.indexer.q_norm.weight": np.full((IDX_D,), 1.1958, dtype=np.float32),
                "blk.40.indexer.k_norm.weight": np.full((IDX_D,), 1.2013, dtype=np.float32),
            }
            for name, arr in norms.items():
                w.add_tensor(name, arr)

            # HC down_inject (Q8_0 [HC_DIM, LR + HC]) and up/head (Q8_0)
            di_attn_f32 = rng.normal(0.0, 0.1, size=(LR + HC, HC_DIM)).astype(np.float32)
            di_ffn_f32 = rng.normal(0.0, 0.1, size=(LR + HC, HC_DIM)).astype(np.float32)
            _add_quant_tensor(w, "blk.40.hc_attn_down_inject.weight", _q8_0_u8(di_attn_f32), [HC_DIM, LR + HC], Q.Q8_0)
            _add_quant_tensor(w, "blk.40.hc_ffn_down_inject.weight", _q8_0_u8(di_ffn_f32), [HC_DIM, LR + HC], Q.Q8_0)
            _add_quant_tensor(w, "blk.40.hc_attn_up.weight", np.zeros((HC_DIM, (LR // 32) * 34), dtype=np.uint8), [LR, HC_DIM], Q.Q8_0)
            _add_quant_tensor(w, "blk.40.hc_ffn_up.weight", np.zeros((HC_DIM, (LR // 32) * 34), dtype=np.uint8), [LR, HC_DIM], Q.Q8_0)
            _add_quant_tensor(w, "blk.40.nextn.hc_head_down.weight", np.zeros((LR, (HC_DIM // 32) * 34), dtype=np.uint8), [HC_DIM, LR], Q.Q8_0)
            _add_quant_tensor(w, "blk.40.nextn.hc_head_up.weight", np.zeros((HC_DIM, (LR // 32) * 34), dtype=np.uint8), [LR, HC_DIM], Q.Q8_0)

            # Routers (F32 in GGUF -> must become bf16 without +1.0!)
            gate_inp = rng.normal(0.0, 0.05, size=(NE, H)).astype(np.float32)
            shexp_gate = rng.normal(0.0, 0.05, size=(H,)).astype(np.float32)
            w.add_tensor("blk.40.ffn_gate_inp.weight", gate_inp)
            w.add_tensor("blk.40.ffn_gate_inp_shexp.weight", shexp_gate)

            # Projections (Q8_0)
            _add_quant_tensor(w, "blk.40.attn_q.weight", np.zeros((NH * 2 * HD, gu_row), dtype=np.uint8), [H, NH * 2 * HD], Q.Q8_0)
            _add_quant_tensor(w, "blk.40.attn_k.weight", np.zeros((NKV * HD, gu_row), dtype=np.uint8), [H, NKV * HD], Q.Q8_0)
            _add_quant_tensor(w, "blk.40.attn_v.weight", np.zeros((NKV * HD, gu_row), dtype=np.uint8), [H, NKV * HD], Q.Q8_0)
            _add_quant_tensor(w, "blk.40.attn_output.weight", np.zeros((H, ((NH * HD) // 32) * 34), dtype=np.uint8), [NH * HD, H], Q.Q8_0)
            _add_quant_tensor(w, "blk.40.ffn_gate_shexp.weight", np.zeros((FF, gu_row), dtype=np.uint8), [H, FF], Q.Q8_0)
            _add_quant_tensor(w, "blk.40.ffn_up_shexp.weight", np.zeros((FF, gu_row), dtype=np.uint8), [H, FF], Q.Q8_0)
            _add_quant_tensor(w, "blk.40.ffn_down_shexp.weight", np.zeros((H, d_row), dtype=np.uint8), [FF, H], Q.Q8_0)

            # Indexer Q/K (BF16 in GGUF -> fused Q8_0)
            idx_q = rng.normal(0.0, 0.2, size=(IDX_H * IDX_D, H)).astype(np.float32)
            idx_k = rng.normal(0.0, 0.2, size=(IDX_D, H)).astype(np.float32)
            _add_quant_tensor(w, "blk.40.indexer.q_proj.weight", _bf16_u8(idx_q), [H, IDX_H * IDX_D], Q.BF16)
            _add_quant_tensor(w, "blk.40.indexer.k_proj.weight", _bf16_u8(idx_k), [H, IDX_D], Q.BF16)

            w.write_header_to_file()
            w.write_kv_data_to_file()
            w.write_tensors_to_file()
            w.close()

            self._run_cli(gguf_path, out_dir)

            # Experts check
            em = _read_experts_meta(out_dir)
            blob_sz = 2 * FF * gu_row + H * d_row
            self.assertEqual(em, {
                "format": "native",
                "gu_type": str(int(Q.Q8_0)),
                "d_type": str(int(Q.Q8_0)),
                "n_expert": str(NE),
                "n_embd": str(H),
                "n_ff": str(FF),
                "blob_bytes": str(blob_sz),
            })
            exp_bin = (out_dir / "experts.bin").read_bytes()
            self.assertEqual(len(exp_bin), NE * blob_sz)
            self.assertEqual(exp_bin[:blob_sz], g_raw[0].tobytes() + u_raw[0].tobytes() + d_raw[0].tobytes())
            self.assertEqual(exp_bin[(NE - 1) * blob_sz:], g_raw[NE - 1].tobytes() + u_raw[NE - 1].tobytes() + d_raw[NE - 1].tobytes())

            # Dense check
            idx, dense_bin = _read_dense(out_dir)
            self.assertEqual(len(idx), 29)
            self.assertNotIn("token_embd.weight", idx)
            self.assertNotIn("output.weight", idx)

            # eh_proj split matches exact raw Q8_0 halves
            half_b = (H // 32) * 34
            k_e, r_e, c_e, o_e, n_e = idx["fc_embedding.weight"]
            k_h, r_h, c_h, o_h, n_h = idx["fc_hidden.weight"]
            self.assertEqual((k_e, r_e, c_e), ("q8_0", H, H))
            self.assertEqual((k_h, r_h, c_h), ("q8_0", H, H))
            self.assertEqual(dense_bin[o_e:o_e + n_e], np.ascontiguousarray(eh_q8[:, :half_b]).tobytes())
            self.assertEqual(dense_bin[o_h:o_h + n_h], np.ascontiguousarray(eh_q8[:, half_b:]).tobytes())

            # hc_attn_down_inject split
            di_deq = gguf.quants.dequantize(_q8_0_u8(di_attn_f32), Q.Q8_0)
            for name, expected_f32 in (
                ("attn_hyper_connection.input_mix_weight_down.weight", di_deq[:LR, :]),
                ("attn_hyper_connection.block_inject_weight.weight", di_deq[LR:, :]),
            ):
                k, r, c, o, nb = idx[name]
                self.assertEqual((k, r, c), ("bf16", expected_f32.shape[0], expected_f32.shape[1]))
                got_f32 = gguf.quants.dequantize(np.frombuffer(dense_bin[o:o + nb], dtype=np.uint8).reshape(r, c * 2), Q.BF16)
                self.assertTrue(np.allclose(got_f32, expected_f32, atol=1e-2, rtol=1e-2), name)

            # Norms: NO +1.0 applied!
            for rname, want in (
                ("pre_fc_norm_embedding.weight", norms["blk.40.nextn.enorm.weight"]),
                ("pre_fc_norm_hidden.weight", norms["blk.40.nextn.hnorm.weight"]),
                ("hyper_connection_mixer.hc_norm.weight", norms["blk.40.nextn.hc_head_norm.weight"]),
                ("attn_hyper_connection.hc_norm.weight", norms["blk.40.hc_attn_norm.weight"]),
                ("self_attn.q_norm.weight", norms["blk.40.attn_q_norm.weight"]),
            ):
                k, r, c, o, nb = idx[rname]
                self.assertEqual((k, r, c), ("f32", 1, want.size))
                got = np.frombuffer(dense_bin[o:o + nb], dtype=np.float32)
                self.assertTrue(np.array_equal(got, want), rname)

            # Routers converted from F32 -> BF16
            kg, rg, cg, og, nbg = idx["mlp.gate.weight"]
            ks, rs, cs, os_, nbs = idx["mlp.shared_expert_gate.weight"]
            self.assertEqual((kg, rg, cg), ("bf16", NE, H))
            self.assertEqual((ks, rs, cs), ("bf16", 1, H))
            self.assertEqual(dense_bin[og:og + nbg], _bf16_u8(gate_inp).tobytes())
            self.assertEqual(dense_bin[os_:os_ + nbs], _bf16_u8(shexp_gate.reshape(1, H)).tobytes())

            # Indexer Q/K fused -> Q8_0
            ki, ri, ci, oi, nbi = idx["self_attn.indexer.index_qk_proj.weight"]
            self.assertEqual((ki, ri, ci), ("q8_0", (IDX_H + 1) * IDX_D, H))
            qk_ref = np.concatenate([gguf.quants.dequantize(_bf16_u8(idx_q), Q.BF16),
                                     gguf.quants.dequantize(_bf16_u8(idx_k), Q.BF16)], axis=0)
            self.assertEqual(dense_bin[oi:oi + nbi], mtp_rt.q8_0(qk_ref))

    def test_qwen4_blk_bf16_eh_proj_and_q4_0_repack(self) -> None:
        """Non-Q8_0 eh_proj (BF16) and Q4_0 experts/projections are dequantized and repacked cleanly."""
        H, FF, NE, HC, LR = 64, 64, 4, 4, 32
        NH, NKV, HD = 4, 2, 32
        HC_DIM = HC * H
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            gguf_path = td_p / "q4_mtp.gguf"
            out_dir = td_p / "rt"
            w = gguf.GGUFWriter(gguf_path, "qwen4exp")
            w.add_uint32("qwen4exp.block_count", 9)
            w.add_uint32("qwen4exp.nextn_predict_layers", 1)
            w.add_uint32("qwen4exp.embedding_length", H)
            w.add_uint32("qwen4exp.expert_feed_forward_length", FF)
            w.add_uint32("qwen4exp.expert_count", NE)
            w.add_uint32("qwen4exp.hyper_connection.count", HC)
            w.add_uint32("qwen4exp.hyper_connection.low_rank", LR)

            rng = np.random.default_rng(99)
            _add_quant_tensor(w, "blk.8.ffn_gate_exps.weight", np.zeros((NE, FF, (H // 32) * 18), dtype=np.uint8), [H, FF, NE], Q.Q4_0)
            _add_quant_tensor(w, "blk.8.ffn_up_exps.weight", np.zeros((NE, FF, (H // 32) * 18), dtype=np.uint8), [H, FF, NE], Q.Q4_0)
            _add_quant_tensor(w, "blk.8.ffn_down_exps.weight", np.zeros((NE, H, (FF // 32) * 18), dtype=np.uint8), [FF, H, NE], Q.Q4_0)

            eh_f32 = rng.normal(0.0, 0.25, size=(H, 2 * H)).astype(np.float32)
            _add_quant_tensor(w, "blk.8.nextn.eh_proj.weight", _bf16_u8(eh_f32), [2 * H, H], Q.BF16)
            for name, shape in (
                ("blk.8.nextn.enorm.weight", (H,)),
                ("blk.8.nextn.hnorm.weight", (HC_DIM,)),
                ("blk.8.nextn.hc_head_norm.weight", (HC_DIM,)),
                ("blk.8.hc_attn_norm.weight", (HC_DIM,)),
                ("blk.8.hc_ffn_norm.weight", (HC_DIM,)),
                ("blk.8.attn_q_norm.weight", (HD,)),
                ("blk.8.attn_k_norm.weight", (HD,)),
                ("blk.8.ffn_gate_inp.weight", (NE, H)),
                ("blk.8.ffn_gate_inp_shexp.weight", (H,)),
            ):
                w.add_tensor(name, np.ones(shape, dtype=np.float32))
            for name, gshape, np_shape in (
                ("blk.8.hc_attn_down_inject.weight", [HC_DIM, LR + HC], (LR + HC, HC_DIM)),
                ("blk.8.hc_ffn_down_inject.weight", [HC_DIM, LR + HC], (LR + HC, HC_DIM)),
                ("blk.8.hc_attn_up.weight", [LR, HC_DIM], (HC_DIM, LR)),
                ("blk.8.hc_ffn_up.weight", [LR, HC_DIM], (HC_DIM, LR)),
                ("blk.8.nextn.hc_head_down.weight", [HC_DIM, LR], (LR, HC_DIM)),
                ("blk.8.nextn.hc_head_up.weight", [LR, HC_DIM], (HC_DIM, LR)),
            ):
                _add_quant_tensor(w, name, _q4_0_u8(np.zeros(np_shape, dtype=np.float32)), gshape, Q.Q4_0)
            for name, gshape, np_shape in (
                ("blk.8.attn_q.weight", [H, NH * 2 * HD], (NH * 2 * HD, H)),
                ("blk.8.attn_k.weight", [H, NKV * HD], (NKV * HD, H)),
                ("blk.8.attn_v.weight", [H, NKV * HD], (NKV * HD, H)),
                ("blk.8.attn_output.weight", [NH * HD, H], (H, NH * HD)),
                ("blk.8.ffn_gate_shexp.weight", [H, FF], (FF, H)),
                ("blk.8.ffn_up_shexp.weight", [H, FF], (FF, H)),
                ("blk.8.ffn_down_shexp.weight", [FF, H], (H, FF)),
            ):
                _add_quant_tensor(w, name, _q4_0_u8(np.zeros(np_shape, dtype=np.float32)), gshape, Q.Q4_0)

            w.write_header_to_file()
            w.write_kv_data_to_file()
            w.write_tensors_to_file()
            w.close()

            self._run_cli(gguf_path, out_dir)
            em = _read_experts_meta(out_dir)
            self.assertEqual(em["gu_type"], str(int(Q.Q4_0)))
            self.assertEqual(em["n_expert"], str(NE))
            idx, dense_bin = _read_dense(out_dir)
            # No indexer tensors -> 26 dense tensors
            self.assertEqual(len(idx), 26)
            eh_bf16 = gguf.quants.dequantize(_bf16_u8(eh_f32), Q.BF16)
            _, _, _, o_e, n_e = idx["fc_embedding.weight"]
            _, _, _, o_h, n_h = idx["fc_hidden.weight"]
            self.assertEqual(dense_bin[o_e:o_e + n_e], mtp_rt.q8_0(eh_bf16[:, :H]))
            self.assertEqual(dense_bin[o_h:o_h + n_h], mtp_rt.q8_0(eh_bf16[:, H:]))


    def test_legacy_flash_next_native_q4_0(self) -> None:
        H, FF, NE, HC, LR = 64, 64, 4, 4, 32
        NH, NKV, HD = 4, 2, 32
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            gguf_path = td_p / "mtp-q4_0.gguf"
            out_dir = td_p / "rt"
            w = gguf.GGUFWriter(gguf_path, "qwen4exp-mtp")
            w.add_uint32("qwen4exp.embedding_length", H)
            w.add_uint32("qwen4exp.expert_feed_forward_length", FF)
            w.add_uint32("qwen4exp.expert_count", NE)

            gu_raw = _q4_0_u8(np.zeros((NE, 2 * FF, H), dtype=np.float32))
            dn_raw = _q4_0_u8(np.zeros((NE, H, FF), dtype=np.float32))
            _add_quant_tensor(w, "mtp.layers.0.mlp.experts.gate_up_proj", gu_raw, [H, 2 * FF, NE], Q.Q4_0)
            _add_quant_tensor(w, "mtp.layers.0.mlp.experts.down_proj", dn_raw, [FF, H, NE], Q.Q4_0)
            for name, shape in (
                ("mtp.pre_fc_norm_embedding.weight", (H,)),
                ("mtp.pre_fc_norm_hidden.weight", (HC * H,)),
                ("mtp.hyper_connection_mixer.hc_norm.weight", (HC * H,)),
                ("mtp.layers.0.attn_hyper_connection.hc_norm.weight", (HC * H,)),
                ("mtp.layers.0.mlp_hyper_connection.hc_norm.weight", (HC * H,)),
                ("mtp.layers.0.self_attn.q_norm.weight", (HD,)),
                ("mtp.layers.0.self_attn.k_norm.weight", (HD,)),
            ):
                w.add_tensor(name, np.zeros(shape, dtype=np.float32))
            for name, gshape, np_shape in (
                ("mtp.fc_embedding.weight", [H, H], (H, H)),
                ("mtp.fc_hidden.weight", [H, H], (H, H)),
                ("mtp.hyper_connection_mixer.input_mix_weight_down.weight", [HC * H, LR], (LR, HC * H)),
                ("mtp.hyper_connection_mixer.input_mix_weight_up.weight", [LR, HC * H], (HC * H, LR)),
                ("mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight", [HC * H, LR], (LR, HC * H)),
                ("mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight", [LR, HC * H], (HC * H, LR)),
                ("mtp.layers.0.attn_hyper_connection.block_inject_weight.weight", [HC * H, HC], (HC, HC * H)),
                ("mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight", [HC * H, LR], (LR, HC * H)),
                ("mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight", [LR, HC * H], (HC * H, LR)),
                ("mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight", [HC * H, HC], (HC, HC * H)),
                ("mtp.layers.0.mlp.gate.weight", [H, NE], (NE, H)),
                ("mtp.layers.0.mlp.shared_expert_gate.weight", [H, 1], (1, H)),
                ("mtp.layers.0.mlp.shared_expert.gate_proj.weight", [H, FF], (FF, H)),
                ("mtp.layers.0.mlp.shared_expert.up_proj.weight", [H, FF], (FF, H)),
                ("mtp.layers.0.mlp.shared_expert.down_proj.weight", [FF, H], (H, FF)),
                ("mtp.layers.0.self_attn.q_proj.weight", [H, NH * 2 * HD], (NH * 2 * HD, H)),
                ("mtp.layers.0.self_attn.k_proj.weight", [H, NKV * HD], (NKV * HD, H)),
                ("mtp.layers.0.self_attn.v_proj.weight", [H, NKV * HD], (NKV * HD, H)),
                ("mtp.layers.0.self_attn.o_proj.weight", [NH * HD, H], (H, NH * HD)),
            ):
                _add_quant_tensor(w, name, _bf16_u8(np.zeros(np_shape, dtype=np.float32)), gshape, Q.BF16)
            w.write_header_to_file()
            w.write_kv_data_to_file()
            w.write_tensors_to_file()
            w.close()

            self._run_cli(gguf_path, out_dir)
            em = _read_experts_meta(out_dir)
            self.assertEqual(em["format"], "native")
            self.assertEqual(em["gu_type"], str(int(Q.Q4_0)))
            self.assertEqual(em["d_type"], str(int(Q.Q4_0)))
            self.assertEqual(em["n_expert"], str(NE))
            self.assertEqual(em["n_embd"], str(H))
            self.assertEqual(em["n_ff"], str(FF))
            self.assertEqual((out_dir / "experts.bin").stat().st_size, NE * int(em["blob_bytes"]))

    def test_qwen4_blk_multishard_and_bad_shape_rejected(self):
        H, FF, NE, HC, LR = 64, 32, 4, 2, 16
        NH, NKV, HD = 4, 2, 16
        IQ_H, IKD = 2, 16
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            s1 = d / "m-00001-of-00002.gguf"
            s2 = d / "m-00002-of-00002.gguf"

            w1 = gguf.GGUFWriter(s1, "qwen4exp")
            w1.add_uint32("qwen4exp.block_count", 5)
            w1.add_uint32("qwen4exp.nextn_predict_layers", 1)
            w1.add_uint32("qwen4exp.embedding_length", H)
            w1.add_uint32("qwen4exp.expert_count", NE)
            w1.add_uint32("qwen4exp.expert_feed_forward_length", FF)
            w1.add_uint32("qwen4exp.hyper_connection.count", HC)
            w1.add_uint32("qwen4exp.hyper_connection.low_rank", LR)
            w1.write_header_to_file()
            w1.write_kv_data_to_file()
            w1.write_tensors_to_file()
            w1.close()

            w2 = gguf.GGUFWriter(s2, "qwen4exp")
            bp = "blk.4."
            _add_quant_tensor(w2, bp + "ffn_gate_exps.weight", _q8_0_u8(np.zeros((NE, FF, H), dtype=np.float32)), [H, FF, NE], Q.Q8_0)
            _add_quant_tensor(w2, bp + "ffn_up_exps.weight", _q8_0_u8(np.zeros((NE, FF, H), dtype=np.float32)), [H, FF, NE], Q.Q8_0)
            _add_quant_tensor(w2, bp + "ffn_down_exps.weight", _q8_0_u8(np.zeros((NE, H, FF), dtype=np.float32)), [FF, H, NE], Q.Q8_0)
            _add_quant_tensor(w2, bp + "nextn.eh_proj.weight", _q8_0_u8(np.zeros((H, 2 * H), dtype=np.float32)), [2 * H, H], Q.Q8_0)
            for sfx, np_shape in (
                ("nextn.enorm.weight", (H,)),
                ("nextn.hnorm.weight", (HC * H,)),
                ("nextn.hc_head_norm.weight", (HC * H,)),
                ("hc_attn_norm.weight", (HC * H,)),
                ("hc_ffn_norm.weight", (HC * H,)),
                ("attn_q_norm.weight", (HD,)),
                ("attn_k_norm.weight", (HD,)),
                ("indexer.q_norm.weight", (IKD,)),
                ("indexer.k_norm.weight", (IKD,)),
            ):
                w2.add_tensor(bp + sfx, np.ones(np_shape, dtype=np.float32), raw_dtype=Q.F32)
            for sfx, np_shape in (
                ("hc_attn_down_inject.weight", (LR + HC, HC * H)),
                ("hc_ffn_down_inject.weight", (LR + HC, HC * H)),
                ("hc_attn_up.weight", (HC * H, LR)),
                ("hc_ffn_up.weight", (HC * H, LR)),
                ("nextn.hc_head_down.weight", (LR, HC * H)),
                ("nextn.hc_head_up.weight", (HC * H, LR)),
                ("ffn_gate_inp.weight", (NE, H)),
                ("ffn_gate_inp_shexp.weight", (1, H)),
            ):
                w2.add_tensor(bp + sfx, np.zeros(np_shape, dtype=np.float32), raw_dtype=Q.F32)
            for sfx, gshape, np_shape in (
                ("attn_q.weight", [H, NH * 2 * HD], (NH * 2 * HD, H)),
                ("attn_k.weight", [H, NKV * HD], (NKV * HD, H)),
                ("attn_v.weight", [H, NKV * HD], (NKV * HD, H)),
                ("attn_output.weight", [NH * HD, H], (H, NH * HD)),
                ("ffn_gate_shexp.weight", [H, FF], (FF, H)),
                ("ffn_up_shexp.weight", [H, FF], (FF, H)),
                ("ffn_down_shexp.weight", [FF, H], (H, FF)),
                ("indexer.q_proj.weight", [H, IQ_H * IKD], (IQ_H * IKD, H)),
                ("indexer.k_proj.weight", [H, IKD], (IKD, H)),
            ):
                _add_quant_tensor(w2, bp + sfx, _bf16_u8(np.zeros(np_shape, dtype=np.float32)), gshape, Q.BF16)
            w2.write_header_to_file()
            w2.write_kv_data_to_file()
            w2.write_tensors_to_file()
            w2.close()

            out_dir = d / "rt"
            self._run_cli(s1, out_dir)
            self.assertEqual(_read_experts_meta(out_dir)["n_expert"], str(NE))

            s_bad = d / "bad.gguf"
            wb = gguf.GGUFWriter(s_bad, "qwen4exp")
            wb.add_uint32("qwen4exp.block_count", 5)
            wb.add_uint32("qwen4exp.nextn_predict_layers", 1)
            wb.add_uint32("qwen4exp.embedding_length", H)
            wb.add_uint32("qwen4exp.expert_count", NE)
            wb.add_uint32("qwen4exp.expert_feed_forward_length", FF)
            wb.add_uint32("qwen4exp.hyper_connection.count", HC)
            wb.add_uint32("qwen4exp.hyper_connection.low_rank", LR)
            _add_quant_tensor(wb, bp + "ffn_gate_exps.weight", _q8_0_u8(np.zeros((NE, FF, H), dtype=np.float32)), [H, FF, NE], Q.Q8_0)
            _add_quant_tensor(wb, bp + "ffn_up_exps.weight", _q8_0_u8(np.zeros((NE, FF, H), dtype=np.float32)), [H, FF, NE], Q.Q8_0)
            _add_quant_tensor(wb, bp + "ffn_down_exps.weight", _q8_0_u8(np.zeros((NE, H, FF), dtype=np.float32)), [FF, H, NE], Q.Q8_0)
            _add_quant_tensor(wb, bp + "nextn.eh_proj.weight", _q8_0_u8(np.zeros((H, 2 * H), dtype=np.float32)), [2 * H, H], Q.Q8_0)
            wb.add_tensor(bp + "hc_attn_down_inject.weight", np.zeros((LR + HC - 1, HC * H), dtype=np.float32), raw_dtype=Q.F32)
            for sfx, np_shape in (
                ("nextn.enorm.weight", (H,)),
                ("nextn.hnorm.weight", (HC * H,)),
                ("nextn.hc_head_norm.weight", (HC * H,)),
                ("hc_attn_norm.weight", (HC * H,)),
                ("hc_ffn_norm.weight", (HC * H,)),
                ("attn_q_norm.weight", (HD,)),
                ("attn_k_norm.weight", (HD,)),
            ):
                wb.add_tensor(bp + sfx, np.ones(np_shape, dtype=np.float32), raw_dtype=Q.F32)
            wb.write_header_to_file()
            wb.write_kv_data_to_file()
            wb.write_tensors_to_file()
            wb.close()
            proc = subprocess.run(
                [sys.executable, str(TOOLS_DIR / "mtp_rt.py"), "--gguf", str(s_bad), "--out", str(d / "rt-bad")],
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("expected shape", proc.stdout + proc.stderr)


    def test_unsupported_expert_dtypes_and_3d_shape_rejected(self):
        H, FF, NE, HC, LR = 64, 32, 4, 2, 16
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            # Unsupported down dtype (IQ2_XXS or BF16) must raise ValueError cleanly
            bad_dtype_gguf = d / "bad_dtype.gguf"
            w = gguf.GGUFWriter(bad_dtype_gguf, "qwen4exp")
            w.add_uint32("qwen4exp.block_count", 2)
            w.add_uint32("qwen4exp.nextn_predict_layers", 1)
            w.add_uint32("qwen4exp.embedding_length", H)
            w.add_uint32("qwen4exp.expert_count", NE)
            w.add_uint32("qwen4exp.expert_feed_forward_length", FF)
            w.add_uint32("qwen4exp.hyper_connection.count", HC)
            w.add_uint32("qwen4exp.hyper_connection.low_rank", LR)
            bp = "blk.1."
            _add_quant_tensor(w, bp + "ffn_gate_exps.weight", _bf16_u8(np.zeros((NE, FF, H), dtype=np.float32)), [H, FF, NE], Q.BF16)
            _add_quant_tensor(w, bp + "ffn_up_exps.weight", _bf16_u8(np.zeros((NE, FF, H), dtype=np.float32)), [H, FF, NE], Q.BF16)
            _add_quant_tensor(w, bp + "ffn_down_exps.weight", _bf16_u8(np.zeros((NE, H, FF), dtype=np.float32)), [FF, H, NE], Q.BF16)
            _add_quant_tensor(w, bp + "nextn.eh_proj.weight", _q8_0_u8(np.zeros((H, 2 * H), dtype=np.float32)), [2 * H, H], Q.Q8_0)
            w.write_header_to_file()
            w.write_kv_data_to_file()
            w.write_tensors_to_file()
            w.close()
            r = mtp_rt._open_readers(bad_dtype_gguf)[0]
            tens = {t.name: t for t in r.tensors}
            with self.assertRaisesRegex(ValueError, "unsupported native expert"):
                mtp_rt._run_qwen4_blk(r, tens, d / "out1")

            # Transposed 3D expert shape with same byte size must be refused
            bad_shape_gguf = d / "bad_shape.gguf"
            w2 = gguf.GGUFWriter(bad_shape_gguf, "qwen4exp")
            w2.add_uint32("qwen4exp.block_count", 2)
            w2.add_uint32("qwen4exp.nextn_predict_layers", 1)
            w2.add_uint32("qwen4exp.embedding_length", H)
            w2.add_uint32("qwen4exp.expert_count", NE)
            w2.add_uint32("qwen4exp.expert_feed_forward_length", FF)
            w2.add_uint32("qwen4exp.hyper_connection.count", HC)
            w2.add_uint32("qwen4exp.hyper_connection.low_rank", LR)
            _add_quant_tensor(w2, bp + "ffn_gate_exps.weight", _q8_0_u8(np.zeros((FF, NE, H), dtype=np.float32)), [H, NE, FF], Q.Q8_0)
            _add_quant_tensor(w2, bp + "ffn_up_exps.weight", _q8_0_u8(np.zeros((NE, FF, H), dtype=np.float32)), [H, FF, NE], Q.Q8_0)
            _add_quant_tensor(w2, bp + "ffn_down_exps.weight", _q8_0_u8(np.zeros((NE, H, FF), dtype=np.float32)), [FF, H, NE], Q.Q8_0)
            _add_quant_tensor(w2, bp + "nextn.eh_proj.weight", _q8_0_u8(np.zeros((H, 2 * H), dtype=np.float32)), [2 * H, H], Q.Q8_0)
            w2.write_header_to_file()
            w2.write_kv_data_to_file()
            w2.write_tensors_to_file()
            w2.close()
            r2 = mtp_rt._open_readers(bad_shape_gguf)[0]
            tens2 = {t.name: t for t in r2.tensors}
            with self.assertRaisesRegex(ValueError, "unexpected shape"):
                mtp_rt._run_qwen4_blk(r2, tens2, d / "out2")

    def test_legacy_q2_0_q4lite_s2_and_f16_q8_projection(self):
        # Verify q4_lite-sized (256, 64, 8) Q2_0 legacy GGUF emits S2 layout without experts.txt and handles F16 Q8 projections
        H, FF, NE, HC, LR = 128, 64, 8, 4, 32
        NH, NKV, HD = 16, 2, 16
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            p = d / "q4lite-legacy-q2.gguf"
            out_dir = d / "rt"
            w = gguf.GGUFWriter(p, "qwen4exp-mtp")
            w.add_uint32("qwen4exp-mtp.embedding_length", H)
            w.add_uint32("qwen4exp-mtp.expert_feed_forward_length", FF)
            w.add_uint32("qwen4exp-mtp.expert_count", NE)
            gu_raw = np.zeros((NE, 2 * FF, (H // 64) * 18), dtype=np.uint8)
            dn_raw = np.zeros((NE, H, (FF // 64) * 18), dtype=np.uint8)
            _add_quant_tensor(w, "mtp.layers.0.mlp.experts.gate_up_proj", gu_raw, [H, 2 * FF, NE], Q.Q2_0)
            _add_quant_tensor(w, "mtp.layers.0.mlp.experts.down_proj", dn_raw, [FF, H, NE], Q.Q2_0)
            w.add_tensor("mtp.layers.0.self_attn.k_norm.weight", np.ones((HD,), dtype=np.float32), raw_dtype=Q.F32)
            # Store a Q8 projection as F16 (previously corrupted as BF16 in _run_legacy)
            f16_mat = np.ones((H, H), dtype=np.float16) * 0.5
            w.add_tensor("mtp.fc_embedding.weight", f16_mat, raw_dtype=Q.F16)
            w.add_tensor("mtp.fc_hidden.weight", np.zeros((H, H), dtype=np.uint16), raw_dtype=Q.BF16)
            w.write_header_to_file()
            w.write_kv_data_to_file()
            w.write_tensors_to_file()
            w.close()
            self._run_cli(p, out_dir)
            self.assertFalse((out_dir / "experts.txt").exists(), "Q2_0 S2 layout must not write experts.txt")
            self.assertEqual((out_dir / "experts.bin").stat().st_size, NE * 3 * (H * FF * 18 // 64))
            dense_lines = {ln.split()[0]: ln.split() for ln in (out_dir / "dense.txt").read_text().splitlines() if ln}
            self.assertEqual(dense_lines["fc_embedding.weight"][1], "q8_0")
            off, nb = int(dense_lines["fc_embedding.weight"][4]), int(dense_lines["fc_embedding.weight"][5])
            blob = (out_dir / "dense.bin").read_bytes()[off:off + nb]
            deq = gguf.quants.dequantize(np.frombuffer(blob, dtype=np.uint8), Q.Q8_0).reshape(H, H)
            np.testing.assert_allclose(deq, 0.5, atol=0.01)


if __name__ == "__main__":
    unittest.main()
