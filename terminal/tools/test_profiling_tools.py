"""Tests for Qwen4 / non-48-layer parameterization in profiling tools and mtp_pack provenance."""
from __future__ import annotations

import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS_DIR))

import bench_eviction as BE  # noqa: E402
import collect_profile_traces as CPT  # noqa: E402
import make_profile as MP  # noqa: E402
import make_profile_mix as MPM  # noqa: E402
import mtp_pack as MTPK  # noqa: E402
import replay_cache_policy as RCP  # noqa: E402


def _write_trace(path: Path, n_layers: int, k: int = 8, windows: int = 2) -> None:
    buf = bytearray()
    for w in range(windows):
        for l in range(n_layers):
            ids = [(l * 3 + i + w) % 256 for i in range(k)]
            wts = [1.0 / k] * k
            buf += struct.pack("<ii", l, k)
            buf += struct.pack(f"<{k}i", *ids)
            buf += struct.pack(f"<{k}f", *wts)
    path.write_bytes(bytes(buf))


def _write_profile(path: Path, n_layers: int, n_expert: int) -> None:
    pairs = [(l, e) for e in range(n_expert) for l in range(n_layers)]
    orig = MP.N_LAYER
    MP.N_LAYER = n_layers
    try:
        MP.write_profile(str(path), pairs, n_expert=n_expert)
    finally:
        MP.N_LAYER = orig


class TestProfilingTools(unittest.TestCase):
    def test_make_profile_mix_n_layer_40(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            tr = d / "t40.trace"
            out = d / "prof40.bin"
            _write_trace(tr, n_layers=40, k=8, windows=2)
            proc = subprocess.run(
                [sys.executable, str(TOOLS_DIR / "make_profile_mix.py"),
                 f"{tr}:1", "--n-layer", "40", "--n-expert", "256", "--out", str(out)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
            blob = out.read_bytes()
            ver, nl, ne, slots, n = struct.unpack_from("<5I", blob, 4)
            self.assertEqual((ver, nl, ne, slots, n), (1, 40, 256, 40 * 256, 40 * 256))

            bad = subprocess.run(
                [sys.executable, str(TOOLS_DIR / "make_profile_mix.py"),
                 f"{tr}:1", "--n-layer", "0", "--out", str(d / "bad.bin")],
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(bad.returncode, 0)

    def test_replay_cache_policy_40x256_and_empty_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            tr = d / "t40.trace"
            prof = d / "prof40.bin"
            _write_trace(tr, n_layers=40, k=8, windows=3)
            _write_profile(prof, n_layers=40, n_expert=256)

            wins, k = RCP.load_trace(str(tr), n_layers=40)
            self.assertEqual(k, 8)
            self.assertEqual(len(wins), 3)
            init = RCP.load_profile(str(prof), 4096)
            self.assertGreater(RCP.static_oracle(wins, 4096, n_layers=40, n_expert=256), 0.0)
            sim = RCP.simulate(wins, init, RCP.Policy(), n_layers=40, n_expert=256)
            self.assertEqual(sim["windows"], 3)

            # CLI end-to-end
            proc = subprocess.run(
                [sys.executable, str(TOOLS_DIR / "replay_cache_policy.py"),
                 str(tr), str(prof), "4096", "--n-layer", "40", "--n-expert", "256"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
            self.assertIn("windows 3 k 8", proc.stdout)

            # Empty / 0-window trace guard
            empty = d / "empty.trace"
            empty.write_bytes(b"")
            ewins, ek = RCP.load_trace(str(empty), n_layers=40)
            self.assertEqual((ewins, ek), ([], 0))
            self.assertEqual(RCP.static_oracle([], 128, n_layers=40, n_expert=256), 0.0)
            bad = subprocess.run(
                [sys.executable, str(TOOLS_DIR / "replay_cache_policy.py"),
                 str(tr), str(prof), "4096", "--n-layer", "48", "--n-expert", "256"],
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn("no complete 48-layer windows", bad.stderr)

    def test_bench_eviction_n_layer_40(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            tr = d / "t40.trace"
            prof = d / "prof40.bin"
            csv = d / "out.csv"
            _write_trace(tr, n_layers=40, k=8, windows=4)
            _write_profile(prof, n_layers=40, n_expert=256)
            proc = subprocess.run(
                [sys.executable, str(TOOLS_DIR / "bench_eviction.py"),
                 str(tr), "--n-layer", "40", "--n-expert", "256",
                 "--slots", "512", "--policies", "lru,fill-only",
                 "--prefill", str(prof), "--csv", str(csv)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
            self.assertTrue(csv.exists())
            self.assertIn("lru", csv.read_text())

    def test_collect_profile_traces_pre_and_think_tag(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            tdir = d / "tok"
            tdir.mkdir()
            vocab = {"<|im_start|>": 0, "<|im_end|>": 1, "<think>": 2, "</think>": 3,
                     "user": 4, "assistant": 5, "h": 6, "i": 7, "hi": 8, "\u010a": 9}
            (tdir / "vocab.json").write_text(json.dumps(vocab))
            (tdir / "merges.txt").write_text("h i")
            (tdir / "token_type.json").write_text(json.dumps([3, 3, 3, 3, 3, 3, 1, 1, 1, 1]))
            corpus = d / "corpus.json"
            corpus.write_text(json.dumps([{"d": "p0", "p": "hi"}]))
            cfg = d / "cfg.json"
            cfg.write_text(json.dumps({"exe": sys.executable, "args": ["-V"], "env": {}, "tokenizer": str(tdir)}))
            out = d / "out"

            def fake_run(cmd, cwd=None, env=None, capture_output=True, text=True):
                (out / "c00.trace").write_bytes(b"\x01")
                return mock.Mock(returncode=0, stderr="")

            with mock.patch.object(CPT.subprocess, "run", side_effect=fake_run):
                with mock.patch.object(sys, "argv", [
                    "collect_profile_traces.py", str(cfg), str(out),
                    "--corpus", str(corpus), "--pre", "qwen35", "--think-tag", "<think></think>\n",
                ]):
                    CPT.main()
            self.assertTrue((out / "c00.tok").exists())

    def test_mtp_pack_source_flag_and_inventory(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            src = d / "src"
            src.mkdir()
            norm = np.ones((4,), dtype=np.float32).astype(np.float16).view("<u2")
            f = src / "norm.bin"
            # write raw bf16 (upper 16 bits of 1.0f = 0x3f80)
            np.full((4,), 0x3F80, dtype="<u2").tofile(f)
            (src / "mtp-manifest.json").write_text(json.dumps([
                {"name": "mtp.norm.weight", "file": "norm.bin", "shape": [4], "sha256": "0" * 64},
            ]))
            (src / "mtp-inventory.json").write_text(json.dumps({"repo": "ExampleOrg/Qwen4-Test"}))

            out1 = d / "inv.gguf"
            with mock.patch.object(sys, "argv", ["mtp_pack.py", "--src", str(src), "--out", str(out1)]):
                rc = MTPK.main()
            self.assertEqual(rc, 0)
            r1 = MTPK.gguf.GGUFReader(str(out1))
            self.assertEqual(r1.get_field("strata.mtp.source").contents(), "ExampleOrg/Qwen4-Test BF16 checkpoint, mtp.* tensors")

            out2 = d / "cli.gguf"
            with mock.patch.object(sys, "argv", ["mtp_pack.py", "--src", str(src), "--out", str(out2), "--source", "CustomSrc"]):
                rc2 = MTPK.main()
            self.assertEqual(rc2, 0)
            r2 = MTPK.gguf.GGUFReader(str(out2))
            self.assertEqual(r2.get_field("strata.mtp.source").contents(), "CustomSrc")


if __name__ == "__main__":
    unittest.main()
