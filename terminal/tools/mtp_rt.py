"""tools/mtp_rt.py - plan v0.3 P6: the MTP draft layer's runtime files, from the packed MTP GGUF.

    python tools/mtp_rt.py --gguf <Strata>/mtp-bf16/mtp-q2_0.gguf --out <Strata>/mtp-bf16/rt
    python tools/mtp_rt.py --gguf <Strata>/mtp-bf16/mtp-q4_0.gguf --out <Strata>/mtp-bf16/rt-q4
    python tools/mtp_rt.py --gguf <model>/mtp-Qwen4-35B-A3B-Q8_0.gguf --out <model>/rt

Supports both:
  * Legacy Flash-Next `mtp.layers.0.*` GGUFs (norms are raw Gemma `w`, so `+ 1.0` is applied).
  * Upstream `qwen4exp` GGUFs with a `blk.<N>.*` MTP block (e.g. `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` or
    main Shard 1's `blk.<n_trunk>.*`; norms already store `1 + w` and are written unchanged).

Writes
  experts.bin   routed experts:
                  * Legacy Flash-Next Q2_0 GGUF (2560/640/512): the engine's S2 blob layout
                    (`include/strata/kernels/cpu/expert.hpp`), gate/up rows interleaved (2r = gate r,
                    2r+1 = up r), then down rows; codes plane then fp16 scales plane.
                    Backward-compatible with existing `rt/` packs (no `experts.txt` written).
                  * Native GGUF (Q4_0, IQ4_NL, Q8_0, Q5_K, blk.<N>.* Q2_0, etc.): raw GGUF blocks in
                    `NativeExpertLayout` order ([gate rows | up rows | down rows] per expert), paired
                    with `experts.txt` so `MtpDrafter` dispatches `native_expert_grouped`.
  experts.txt   written for native expert packs: format, gu_type, d_type, n_expert, n_embd, n_ff, blob_bytes.
  dense.bin     every other tensor of the MTP layer: the large projections as Q8_0 (raw copy when already
                Q8_0, else quantized with ggml's reference rounding) so the engine's multi-column MMVQ can
                run them; the hyper-connection and router weights as BF16; the RMSNorm weights as F32.
  dense.txt     one line per tensor: name kind rows cols offset bytes   (kind = q8_0 | bf16 | f32)
"""
from __future__ import annotations
import sys
if sys.platform == "win32":
    # CPython 3.12's WMI helper (_wmi, behind platform.system() / uname()) takes an access violation in a worker thread when WMI refuses the
    # account (0x80041003) and the caller has already gone (DIAG-WINHOST-0216). Without _wmi, platform uses the registry and the environment.
    sys.modules["_wmi"] = None

import argparse
import re
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import gguf_lib  # noqa: E402
gguf = gguf_lib()

LEGACY_H, LEGACY_FF, LEGACY_NE = 2560, 640, 512
# Matches STRATA_GU_FMTS / STRATA_D_FMTS in engine/src/kernels/cuda/iq_kernels.cu (`native_expert_supported`).
NATIVE_GU_TYPES = {
    gguf.GGMLQuantizationType.Q4_0,
    gguf.GGMLQuantizationType.Q4_1,
    gguf.GGMLQuantizationType.Q5_0,
    gguf.GGMLQuantizationType.Q8_0,
    gguf.GGMLQuantizationType.Q2_K,
    gguf.GGMLQuantizationType.Q3_K,
    gguf.GGMLQuantizationType.Q4_K,
    gguf.GGMLQuantizationType.Q5_K,
    gguf.GGMLQuantizationType.Q6_K,
    gguf.GGMLQuantizationType.IQ2_XXS,
    gguf.GGMLQuantizationType.IQ2_XS,
    gguf.GGMLQuantizationType.IQ3_XXS,
    gguf.GGMLQuantizationType.IQ4_NL,
    gguf.GGMLQuantizationType.IQ3_S,
    gguf.GGMLQuantizationType.IQ2_S,
    gguf.GGMLQuantizationType.IQ4_XS,
    gguf.GGMLQuantizationType.IQ1_M,
    gguf.GGMLQuantizationType.Q2_0,
}
NATIVE_D_TYPES = {
    gguf.GGMLQuantizationType.Q4_0,
    gguf.GGMLQuantizationType.Q4_1,
    gguf.GGMLQuantizationType.Q5_0,
    gguf.GGMLQuantizationType.Q5_1,
    gguf.GGMLQuantizationType.Q8_0,
    gguf.GGMLQuantizationType.Q2_K,
    gguf.GGMLQuantizationType.Q3_K,
    gguf.GGMLQuantizationType.Q4_K,
    gguf.GGMLQuantizationType.Q5_K,
    gguf.GGMLQuantizationType.Q6_K,
    gguf.GGMLQuantizationType.IQ3_XXS,
    gguf.GGMLQuantizationType.IQ4_NL,
    gguf.GGMLQuantizationType.IQ3_S,
    gguf.GGMLQuantizationType.IQ4_XS,
    gguf.GGMLQuantizationType.Q2_0,
}
Q8 = {"fc_embedding.weight", "fc_hidden.weight", "self_attn.q_proj.weight", "self_attn.k_proj.weight",
      "self_attn.v_proj.weight", "self_attn.o_proj.weight", "self_attn.indexer.index_qk_proj.weight",
      "mlp.shared_expert.gate_proj.weight", "mlp.shared_expert.up_proj.weight", "mlp.shared_expert.down_proj.weight"}

_BLK_EH_RE = re.compile(r"^blk\.(\d+)\.nextn\.eh_proj\.weight$")
_SHARD_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$")


def _open_readers(path: Path) -> list:
    m = _SHARD_RE.match(path.name)
    if not m:
        return [gguf.GGUFReader(str(path))]
    stem, _, total_s = m.groups()
    total = int(total_s)
    readers = []
    for i in range(1, total + 1):
        shard = path.with_name(f"{stem}-{i:05d}-of-{total_s}.gguf")
        if not shard.exists():
            raise FileNotFoundError(f"missing GGUF shard {shard.name}")
        readers.append(gguf.GGUFReader(str(shard)))
    return readers


def q8_0(x: np.ndarray) -> bytes:
    """ggml quantize_row_q8_0_ref over rows of a 2-D float32 array: 32-value blocks, fp16 d = amax / 127."""
    b = x.reshape(-1, 32).astype(np.float32)
    amax = np.abs(b).max(axis=1)
    d = amax / 127.0
    inv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), 0.0).astype(np.float32)
    v = b * inv[:, None]
    q = (np.sign(v) * np.floor(np.abs(v) + 0.5)).astype(np.int8)
    out = np.empty((b.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


def blob_of(gu: np.ndarray, dn: np.ndarray, h: int, ff: int) -> bytes:
    """gu: (2*ff, h*18//64) Q2_0 rows (gate rows 0..ff-1, up rows ff..2*ff-1); dn: (h, ff*18//64)."""
    if h % 64 != 0 or ff % 64 != 0:
        raise ValueError(f"S2 Q2_0 layout requires H ({h}) and FF ({ff}) divisible by 64")
    expected = 3 * (h * ff * 18 // 64)
    gub = gu.reshape(2 * ff, h // 64, 18)
    inter = np.empty_like(gub)
    inter[0::2] = gub[:ff]
    inter[1::2] = gub[ff:]
    dnb = dn.reshape(h, ff // 64, 18)
    parts = [inter[:, :, 2:].tobytes(), dnb[:, :, 2:].tobytes(), inter[:, :, :2].tobytes(), dnb[:, :, :2].tobytes()]
    out = b"".join(parts)
    assert len(out) == expected, (len(out), expected)
    return out


def _meta_int(r, key: str, default: int | None = None) -> int | None:
    f = r.fields.get(key)
    if f is None:
        return default
    return int(f.contents())


def _meta_str(r, key: str, default: str | None = None) -> str | None:
    f = r.fields.get(key)
    if f is None:
        return default
    return str(f.contents())


def _arch_prefix(r) -> str:
    arch = _meta_str(r, "general.architecture")
    if arch and f"{arch}.embedding_length" in r.fields:
        return f"{arch}."
    if "qwen4exp.embedding_length" in r.fields:
        return "qwen4exp."
    return f"{arch}." if arch else "qwen4exp."


def _dequant_f32(t) -> np.ndarray:
    tt = int(t.tensor_type)
    if tt == int(gguf.GGMLQuantizationType.F32):
        return np.asarray(t.data, dtype=np.float32)
    if tt == int(gguf.GGMLQuantizationType.F16):
        raw = np.asarray(t.data)
        f16 = raw.view(np.float16) if raw.dtype == np.uint16 else raw.astype(np.float16, copy=False)
        return f16.astype(np.float32)
    return gguf.quants.dequantize(np.asarray(t.data), t.tensor_type)


def _to_bf16_bytes(arr: np.ndarray) -> tuple[bytes, int, int]:
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    elif arr.ndim != 2:
        raise ValueError(f"expected 1D or 2D tensor for BF16 conversion, got shape {arr.shape}")
    rows, cols = int(arr.shape[0]), int(arr.shape[1])
    q = gguf.quants.quantize(np.ascontiguousarray(arr, dtype=np.float32), gguf.GGMLQuantizationType.BF16)
    return np.ascontiguousarray(q).tobytes(), rows, cols


def _tensor_to_bf16_entry(t) -> tuple[str, int, int, bytes]:
    if int(t.tensor_type) == int(gguf.GGMLQuantizationType.BF16):
        raw = np.asarray(t.data)
        u16 = raw.view(np.uint16) if raw.dtype != np.uint16 else raw
        cols = int(t.shape[0])
        u16 = u16.reshape(-1, cols)
        rows = int(u16.shape[0])
        return "bf16", rows, cols, np.ascontiguousarray(u16).tobytes()
    raw, rows, cols = _to_bf16_bytes(_dequant_f32(t))
    return "bf16", rows, cols, raw


def _tensor_to_q8_0_entry(t) -> tuple[str, int, int, bytes]:
    cols = int(t.shape[0])
    rows = int(t.shape[1]) if len(t.shape) > 1 else 1
    if cols % 32 != 0:
        raise ValueError(f"{t.name}: Q8_0 requires inner dim ({cols}) divisible by 32")
    if int(t.tensor_type) == int(gguf.GGMLQuantizationType.Q8_0):
        row_bytes = (cols // 32) * 34
        raw = np.asarray(t.data)
        if raw.shape != (rows, row_bytes):
            raise ValueError(f"{t.name}: unexpected Q8_0 shape {raw.shape}, expected ({rows}, {row_bytes})")
        return "q8_0", rows, cols, np.ascontiguousarray(raw).tobytes()
    arr = _dequant_f32(t).reshape(rows, cols)
    return "q8_0", rows, cols, q8_0(arr)


def _tensor_to_f32_norm_entry(t, add_one: bool) -> tuple[str, int, int, bytes]:
    arr = _dequant_f32(t).reshape(-1).astype(np.float32)
    if add_one:
        arr = arr + 1.0
    return "f32", 1, int(arr.size), np.ascontiguousarray(arr).tobytes()


def _write_native_experts(out: Path, gate: np.ndarray, up: np.ndarray | None, dn: np.ndarray,
                          gu_type: int, d_type: int, ne: int, h: int, ff: int) -> tuple[int, str]:
    try:
        gu_enum = gguf.GGMLQuantizationType(gu_type)
        d_enum = gguf.GGMLQuantizationType(d_type)
    except ValueError as e:
        raise ValueError(f"unsupported native expert GGML type id ({gu_type}/{d_type}): {e}") from e
    if gu_enum not in NATIVE_GU_TYPES:
        raise ValueError(f"unsupported native expert gate/up type {gu_enum.name} ({gu_type})")
    if d_enum not in NATIVE_D_TYPES:
        raise ValueError(f"unsupported native expert down type {d_enum.name} ({d_type})")
    gu_blk, gu_bsz = gguf.GGML_QUANT_SIZES[gu_enum]
    d_blk, d_bsz = gguf.GGML_QUANT_SIZES[d_enum]
    if h % gu_blk != 0 or ff % d_blk != 0:
        raise ValueError(f"expert dims ({h}, {ff}) incompatible with {gu_enum.name}/{d_enum.name} blocks ({gu_blk}, {d_blk})")
    gu_row = (h // gu_blk) * gu_bsz
    d_row = (ff // d_blk) * d_bsz
    if up is None:
        if gate.shape != (ne, 2 * ff, gu_row):
            raise ValueError(f"unexpected gate_up shape {gate.shape}; expected ({ne}, {2 * ff}, {gu_row})")
    else:
        if gate.shape != (ne, ff, gu_row) or up.shape != (ne, ff, gu_row):
            raise ValueError(f"unexpected gate/up shapes {gate.shape}, {up.shape}; expected ({ne}, {ff}, {gu_row})")
    if dn.shape != (ne, h, d_row):
        raise ValueError(f"unexpected down shape {dn.shape}; expected ({ne}, {h}, {d_row})")
    # NativeExpertLayout: [gate rows (FF, gu_row) | up rows (FF, gu_row) | down rows (H, d_row)] in raw GGUF blocks.
    blob_bytes = 2 * ff * gu_row + h * d_row
    with open(out / "experts.bin", "wb") as f:
        for e in range(ne):
            if up is None:
                part = np.ascontiguousarray(gate[e]).tobytes() + np.ascontiguousarray(dn[e]).tobytes()
            else:
                part = (
                    np.ascontiguousarray(gate[e]).tobytes()
                    + np.ascontiguousarray(up[e]).tobytes()
                    + np.ascontiguousarray(dn[e]).tobytes()
                )
            assert len(part) == blob_bytes, (len(part), blob_bytes)
            f.write(part)
    (out / "experts.txt").write_text(
        f"format native\n"
        f"gu_type {gu_type}\n"
        f"d_type {d_type}\n"
        f"n_expert {ne}\n"
        f"n_embd {h}\n"
        f"n_ff {ff}\n"
        f"blob_bytes {blob_bytes}\n",
        encoding="utf-8",
    )
    return ne * blob_bytes, f"native {gu_enum.name}/{d_enum.name}"


def _write_dense(out: Path, entries: list[tuple[str, str, int, int, bytes]]) -> tuple[int, list[str]]:
    lines = []
    off = 0
    with open(out / "dense.bin", "wb") as f:
        for short, kind, rows, cols, raw in entries:
            pad = (-off) % 256
            if pad:
                f.write(b"\0" * pad)
                off += pad
            f.write(raw)
            lines.append(f"{short} {kind} {rows} {cols} {off} {len(raw)}")
            off += len(raw)
    (out / "dense.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return off, lines


def _run_legacy(r, tens: dict[str, object], out: Path) -> tuple[int, str, int, list[str]]:
    gu_t = tens["mtp.layers.0.mlp.experts.gate_up_proj"]
    dn_t = tens["mtp.layers.0.mlp.experts.down_proj"]
    p = _arch_prefix(r)
    h = _meta_int(r, f"{p}embedding_length") or int(gu_t.shape[0])
    ff = _meta_int(r, f"{p}expert_feed_forward_length") or (int(gu_t.shape[1]) // 2)
    ne = _meta_int(r, f"{p}expert_count") or int(gu_t.shape[2])

    gu_type = int(gu_t.tensor_type)
    d_type = int(dn_t.tensor_type)
    if tuple(int(d) for d in gu_t.shape) != (h, 2 * ff, ne):
        raise ValueError(f"{gu_t.name}: unexpected shape {list(gu_t.shape)}, expected [{h}, {2 * ff}, {ne}]")
    if tuple(int(d) for d in dn_t.shape) != (ff, h, ne):
        raise ValueError(f"{dn_t.name}: unexpected shape {list(dn_t.shape)}, expected [{ff}, {h}, {ne}]")
    gu = np.ascontiguousarray(np.asarray(gu_t.data)).view(np.uint8)
    dn = np.ascontiguousarray(np.asarray(dn_t.data)).view(np.uint8)
    exp_meta = out / "experts.txt"
    q2_0_id = int(gguf.GGMLQuantizationType.Q2_0)
    if gu_type == q2_0_id and d_type == q2_0_id and h % 64 == 0 and ff % 64 == 0:
        q2_gu_row = (h // 64) * 18
        q2_d_row = (ff // 64) * 18
        assert gu.shape == (ne, 2 * ff, q2_gu_row) and dn.shape == (ne, h, q2_d_row), (gu.shape, dn.shape)
        with open(out / "experts.bin", "wb") as f:
            for e in range(ne):
                f.write(blob_of(gu[e], dn[e], h, ff))
        if exp_meta.exists():
            exp_meta.unlink()
        exp_bytes = ne * 3 * (h * ff * 18 // 64)
        exp_desc = "q2_0 (s2)"
    else:
        exp_bytes, exp_desc = _write_native_experts(out, gu, None, dn, gu_type, d_type, ne, h, ff)

    entries: list[tuple[str, str, int, int, bytes]] = []
    for name, t in tens.items():
        if "experts." in name:
            continue
        short = name[len("mtp."):] if name.startswith("mtp.") else name
        short = short[len("layers.0."):] if short.startswith("layers.0.") else short
        data = np.asarray(t.data)
        if int(t.tensor_type) == int(gguf.GGMLQuantizationType.F32):
            # Legacy Flash-Next packs store raw GemmaRMSNorm weights `w`; engine expects `1 + w`.
            arr = data.astype(np.float32) + 1.0
            entries.append((short, "f32", 1, arr.size, arr.tobytes()))
        elif short in Q8:
            kind, rows, cols, raw = _tensor_to_q8_0_entry(t)
            entries.append((short, kind, rows, cols, raw))
        else:
            kind, rows, cols, raw = _tensor_to_bf16_entry(t)
            entries.append((short, kind, rows, cols, raw))
    dense_bytes, lines = _write_dense(out, entries)
    return exp_bytes, exp_desc, dense_bytes, lines


def _find_mtp_block(r, tens: dict[str, object], p: str) -> int:
    candidates = sorted(int(m.group(1)) for name in tens if (m := _BLK_EH_RE.match(name)))
    block_count = _meta_int(r, f"{p}block_count")
    nextn = _meta_int(r, f"{p}nextn_predict_layers")
    if block_count is not None and nextn is not None and nextn >= 1:
        expected = block_count - nextn
        if f"blk.{expected}.nextn.eh_proj.weight" in tens:
            return expected
        raise KeyError(
            f"expected MTP tensor blk.{expected}.nextn.eh_proj.weight from block_count={block_count}, "
            f"nextn_predict_layers={nextn}; found candidates {candidates}"
        )
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise KeyError("no MTP tensors found (neither mtp.layers.0.* nor blk.<N>.nextn.eh_proj.weight)")
    raise ValueError(f"multiple blk.<N>.nextn.eh_proj.weight blocks found ({candidates}) without block_count/nextn metadata")


def _run_qwen4_blk(r, tens: dict[str, object], out: Path) -> tuple[int, str, int, list[str]]:
    p = _arch_prefix(r)
    blk = _find_mtp_block(r, tens, p)
    bp = f"blk.{blk}."

    def need(suffix: str):
        key = bp + suffix
        if key not in tens:
            raise KeyError(f"missing required MTP tensor {key!r}")
        return tens[key]

    gate_t = need("ffn_gate_exps.weight")
    up_t = need("ffn_up_exps.weight")
    dn_t = need("ffn_down_exps.weight")
    eh_t = need("nextn.eh_proj.weight")

    h = _meta_int(r, f"{p}embedding_length") or int(need("nextn.enorm.weight").shape[0])
    ff = _meta_int(r, f"{p}expert_feed_forward_length") or int(gate_t.shape[1])
    ne = _meta_int(r, f"{p}expert_count") or int(gate_t.shape[2])
    hc = _meta_int(r, f"{p}hyper_connection.count")
    if hc is None:
        hnorm_len = int(need("nextn.hnorm.weight").shape[0])
        if hnorm_len % h != 0:
            raise ValueError(f"nextn.hnorm.weight length {hnorm_len} not divisible by H={h}")
        hc = hnorm_len // h
    hc_lr = _meta_int(r, f"{p}hyper_connection.low_rank") or int(need("nextn.hc_head_up.weight").shape[0])
    hc_dim = hc * h

    gu_type = int(gate_t.tensor_type)
    up_type = int(up_t.tensor_type)
    d_type = int(dn_t.tensor_type)
    if gu_type != up_type:
        raise ValueError(f"gate/up expert dtypes differ: {gu_type} vs {up_type}")

    gu_enum = gguf.GGMLQuantizationType(gu_type)
    d_enum = gguf.GGMLQuantizationType(d_type)
    if gu_enum not in NATIVE_GU_TYPES:
        raise ValueError(f"unsupported native expert gate/up type {gu_enum.name} ({gu_type})")
    if d_enum not in NATIVE_D_TYPES:
        raise ValueError(f"unsupported native expert down type {d_enum.name} ({d_type})")
    gu_blk, gu_bsz = gguf.GGML_QUANT_SIZES[gu_enum]
    d_blk, d_bsz = gguf.GGML_QUANT_SIZES[d_enum]
    if h % gu_blk != 0 or ff % d_blk != 0:
        raise ValueError(f"expert dims ({h}, {ff}) incompatible with {gu_enum.name}/{d_enum.name} blocks ({gu_blk}, {d_blk})")
    gu_row = (h // gu_blk) * gu_bsz
    d_row = (ff // d_blk) * d_bsz

    if tuple(int(d) for d in gate_t.shape) != (h, ff, ne):
        raise ValueError(f"{gate_t.name}: unexpected shape {list(gate_t.shape)}, expected [{h}, {ff}, {ne}]")
    if tuple(int(d) for d in up_t.shape) != (h, ff, ne):
        raise ValueError(f"{up_t.name}: unexpected shape {list(up_t.shape)}, expected [{h}, {ff}, {ne}]")
    if tuple(int(d) for d in dn_t.shape) != (ff, h, ne):
        raise ValueError(f"{dn_t.name}: unexpected shape {list(dn_t.shape)}, expected [{ff}, {h}, {ne}]")
    gate = np.ascontiguousarray(np.asarray(gate_t.data)).view(np.uint8).reshape(ne, ff, gu_row)
    up = np.ascontiguousarray(np.asarray(up_t.data)).view(np.uint8).reshape(ne, ff, gu_row)
    dn = np.ascontiguousarray(np.asarray(dn_t.data)).view(np.uint8).reshape(ne, h, d_row)
    exp_bytes, exp_desc = _write_native_experts(out, gate, up, dn, gu_type, d_type, ne, h, ff)

    dense: dict[str, tuple[str, int, int, bytes]] = {}

    # 1. Split nextn.eh_proj.weight ([2*H, H] in GGUF -> (H, 2*H) row-major: [enorm(e) | hnorm(h)])
    if tuple(int(d) for d in eh_t.shape) != (2 * h, h):
        raise ValueError(f"{eh_t.name}: unexpected shape {list(eh_t.shape)}, expected [{2 * h}, {h}]")
    if int(eh_t.tensor_type) == int(gguf.GGMLQuantizationType.Q8_0) and h % 32 == 0:
        half_b = (h // 32) * 34
        raw_eh = np.asarray(eh_t.data)
        if raw_eh.shape != (h, 2 * half_b):
            raise ValueError(f"{eh_t.name}: unexpected Q8_0 byte shape {raw_eh.shape}, expected ({h}, {2 * half_b})")
        dense["fc_embedding.weight"] = ("q8_0", h, h, np.ascontiguousarray(raw_eh[:, :half_b]).tobytes())
        dense["fc_hidden.weight"] = ("q8_0", h, h, np.ascontiguousarray(raw_eh[:, half_b:]).tobytes())
    else:
        arr_eh = _dequant_f32(eh_t).reshape(h, 2 * h)
        if h % 32 != 0:
            raise ValueError(f"{eh_t.name}: Q8_0 requires H ({h}) divisible by 32")
        dense["fc_embedding.weight"] = ("q8_0", h, h, q8_0(arr_eh[:, :h]))
        dense["fc_hidden.weight"] = ("q8_0", h, h, q8_0(arr_eh[:, h:]))

    # 2. Hyper-connection down_inject splits (or already-split down + inject)
    for src_prefix, dst_prefix in (("hc_attn", "attn_hyper_connection"), ("hc_ffn", "mlp_hyper_connection")):
        di_key = bp + f"{src_prefix}_down_inject.weight"
        if di_key in tens:
            di_t = tens[di_key]
            if tuple(int(d) for d in di_t.shape) != (hc_dim, hc_lr + hc):
                raise ValueError(
                    f"{di_key}: expected shape ({hc_dim}, {hc_lr + hc}), got {tuple(int(d) for d in di_t.shape)}"
                )
            arr_di = _dequant_f32(di_t).reshape(hc_lr + hc, hc_dim)
            down_raw, dr, dc = _to_bf16_bytes(arr_di[:hc_lr, :])
            inj_raw, ir, ic = _to_bf16_bytes(arr_di[hc_lr:, :])
            dense[f"{dst_prefix}.input_mix_weight_down.weight"] = ("bf16", dr, dc, down_raw)
            dense[f"{dst_prefix}.block_inject_weight.weight"] = ("bf16", ir, ic, inj_raw)
        else:
            dense[f"{dst_prefix}.input_mix_weight_down.weight"] = _tensor_to_bf16_entry(need(f"{src_prefix}_down.weight"))
            dense[f"{dst_prefix}.block_inject_weight.weight"] = _tensor_to_bf16_entry(need(f"{src_prefix}_inject.weight"))

    # 3. Norms: qwen4exp GGUFs already apply Gemma `1 + w` during HF->GGUF conversion, so keep raw F32 values.
    norm_map = {
        "nextn.enorm.weight": "pre_fc_norm_embedding.weight",
        "nextn.hnorm.weight": "pre_fc_norm_hidden.weight",
        "nextn.hc_head_norm.weight": "hyper_connection_mixer.hc_norm.weight",
        "hc_attn_norm.weight": "attn_hyper_connection.hc_norm.weight",
        "hc_ffn_norm.weight": "mlp_hyper_connection.hc_norm.weight",
        "attn_q_norm.weight": "self_attn.q_norm.weight",
        "attn_k_norm.weight": "self_attn.k_norm.weight",
    }
    for src_suf, dst_name in norm_map.items():
        dense[dst_name] = _tensor_to_f32_norm_entry(need(src_suf), add_one=False)
    for src_suf, dst_name in (
        ("indexer.q_norm.weight", "self_attn.indexer.q_layernorm.weight"),
        ("indexer.k_norm.weight", "self_attn.indexer.k_layernorm.weight"),
    ):
        if bp + src_suf in tens:
            dense[dst_name] = _tensor_to_f32_norm_entry(tens[bp + src_suf], add_one=False)

    # 4. Remaining BF16 tensors (HC up/head + MoE routers)
    bf16_map = {
        "nextn.hc_head_down.weight": "hyper_connection_mixer.input_mix_weight_down.weight",
        "nextn.hc_head_up.weight": "hyper_connection_mixer.input_mix_weight_up.weight",
        "hc_attn_up.weight": "attn_hyper_connection.input_mix_weight_up.weight",
        "hc_ffn_up.weight": "mlp_hyper_connection.input_mix_weight_up.weight",
        "ffn_gate_inp.weight": "mlp.gate.weight",
        "ffn_gate_inp_shexp.weight": "mlp.shared_expert_gate.weight",
    }
    for src_suf, dst_name in bf16_map.items():
        dense[dst_name] = _tensor_to_bf16_entry(need(src_suf))

    # 5. Q8_0 projections
    q8_map = {
        "attn_q.weight": "self_attn.q_proj.weight",
        "attn_k.weight": "self_attn.k_proj.weight",
        "attn_v.weight": "self_attn.v_proj.weight",
        "attn_output.weight": "self_attn.o_proj.weight",
        "ffn_gate_shexp.weight": "mlp.shared_expert.gate_proj.weight",
        "ffn_up_shexp.weight": "mlp.shared_expert.up_proj.weight",
        "ffn_down_shexp.weight": "mlp.shared_expert.down_proj.weight",
    }
    for src_suf, dst_name in q8_map.items():
        dense[dst_name] = _tensor_to_q8_0_entry(need(src_suf))

    # 6. Indexer Q/K fusion (q_proj + k_proj -> index_qk_proj) if present
    iq_key, ik_key = bp + "indexer.q_proj.weight", bp + "indexer.k_proj.weight"
    iqk_key = bp + "indexer.index_qk_proj.weight"
    if iq_key in tens and ik_key in tens:
        q_t, k_t = tens[iq_key], tens[ik_key]
        if len(q_t.shape) != 2 or int(q_t.shape[0]) != h:
            raise ValueError(f"{iq_key}: expected width {h}, got shape {tuple(int(d) for d in q_t.shape)}")
        if len(k_t.shape) != 2 or int(k_t.shape[0]) != h:
            raise ValueError(f"{ik_key}: expected width {h}, got shape {tuple(int(d) for d in k_t.shape)}")
        q_arr = _dequant_f32(q_t).reshape(int(q_t.shape[1]), h)
        k_arr = _dequant_f32(k_t).reshape(int(k_t.shape[1]), h)
        qk = np.concatenate([q_arr, k_arr], axis=0)
        if h % 32 != 0:
            raise ValueError(f"index_qk_proj requires H ({h}) divisible by 32")
        dense["self_attn.indexer.index_qk_proj.weight"] = ("q8_0", int(qk.shape[0]), h, q8_0(qk))
    elif iqk_key in tens:
        dense["self_attn.indexer.index_qk_proj.weight"] = _tensor_to_q8_0_entry(tens[iqk_key])

    entries = [(name, *dense[name]) for name in sorted(dense)]
    dense_bytes, lines = _write_dense(out, entries)
    return exp_bytes, exp_desc, dense_bytes, lines


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    readers = _open_readers(Path(a.gguf))
    r = readers[0]
    tens = {t.name: t for reader in readers for t in reader.tensors}
    if "mtp.layers.0.mlp.experts.gate_up_proj" in tens:
        exp_bytes, exp_desc, dense_bytes, lines = _run_legacy(r, tens, out)
    else:
        exp_bytes, exp_desc, dense_bytes, lines = _run_qwen4_blk(r, tens, out)
    print(f"experts.bin {exp_bytes} B [{exp_desc}], dense.bin {dense_bytes} B, {len(lines)} tensors -> {out}")
    for l in lines:
        print("  " + l)
    return 0


if __name__ == "__main__":
    sys.exit(main())
