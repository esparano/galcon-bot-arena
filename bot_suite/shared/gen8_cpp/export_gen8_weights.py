#!/usr/bin/env python3
"""Export AClaybrook Gen 8.5 / 8.6 / 8.7d (`.pt`) weights to:
  1. Exact float32 binary (`G8W2` or `G8W3` with `--v2-norm`) for standalone C++17 (`bot_suite/shared/gen8_cpp/`)
  2. Int8 16-group packed pure-VEX weights (`gen8w.vex` / `gen86w.vex` / compact string-packed `const WP` via `--compact-wp`)
"""
from __future__ import annotations

import argparse
import math
import struct
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch

GSIZE = 16  # int8 quantization group size for VEX (same as MiniZero mzw.vex)


def build_specs(n_layers: int) -> Tuple[List[Tuple[str, bool]], List[str]]:
    linear_specs: List[Tuple[str, bool]] = [
        ("tok_in.0", True),
        ("tok_in.3", True),
        ("glob_in.0", True),
        ("glob_in.3", True),
        ("pair_mlp.0", True),
        ("pair_mlp.2", True),
    ]
    for li in range(n_layers):
        linear_specs.extend(
            [
                (f"layers.{li}.qkv", True),
                (f"layers.{li}.out_proj", True),
                (f"layers.{li}.ffn.w_gate_up", True),
                (f"layers.{li}.ffn.w_down", True),
            ]
        )
    linear_specs.extend(
        [
            ("step_ctx_proj", True),
            ("act_gate_head.0", True),
            ("act_gate_head.2", True),
            ("tgt_head.0", True),
            ("tgt_head.2", True),
            ("sel_own_proj", True),
            ("sel_tgt_proj", False),
            ("sel_prod_proj", False),
            ("sel_ex_proj", False),
            ("sel_step_proj", False),
            ("prim_head.1", True),
            ("prim_head.3", True),
            ("sec_head.1", True),
            ("sec_head.3", True),
            ("pct_head.0", True),
            ("pct_head.2", True),
            ("val_key", False),
            ("val_val", False),
            ("val_wdl_head.0", True),
            ("val_wdl_head.3", True),
            ("val_wdl_head.5", True),
        ]
    )

    ln_specs: List[str] = ["tok_in.1", "glob_in.1"]
    for li in range(n_layers):
        ln_specs.extend([f"layers.{li}.norm1", f"layers.{li}.norm2"])
    ln_specs.extend(["final_norm", "val_wdl_head.1"])
    return linear_specs, ln_specs


def _fmt_float(v: float) -> str:
    if v == 0.0:
        return "0"
    return f"{float(v):.7g}"


def _fmt_float_list(arr: np.ndarray) -> str:
    return ",".join(_fmt_float(float(x)) for x in arr.ravel())


def _pack_wp_ascii(q_bytes: np.ndarray) -> str:
    """Pack uint8 array into Base-85 printable ASCII (5 chars per 4 bytes, 1.25 B/byte)."""
    pad = (4 - (q_bytes.size % 4)) % 4
    qp = np.concatenate([q_bytes, np.zeros(pad, dtype=np.uint8)]) if pad else q_bytes
    quad = qp.reshape(-1, 4).astype(np.uint64)
    v = quad[:, 0] | (quad[:, 1] << 8) | (quad[:, 2] << 16) | (quad[:, 3] << 24)
    c4 = v % 85
    v //= 85
    c3 = v % 85
    v //= 85
    c2 = v % 85
    v //= 85
    c1 = v % 85
    c0 = v // 85
    vals = np.stack([c0, c1, c2, c3, c4], axis=1).astype(np.int32).ravel()
    codes = vals + 35
    codes = np.where(codes >= 92, codes + 1, codes).astype(np.uint8)
    return codes.tobytes().decode("ascii")


def _pack_wsc_ascii(wsc: List[float]) -> str:
    """Pack positive float scales into 2 bytes each (10-bit mantissa + 6-bit exp) in Base-85 (2.5 chars/scale)."""
    raw = bytearray(len(wsc) * 2)
    for i, sc in enumerate(wsc):
        if sc <= 0.0:
            mant, exp_idx = 0, 0
        else:
            m, e = math.frexp(float(sc))
            mant = int(round(m * 1024.0))
            if mant >= 1024:
                mant = 512
                e += 1
            exp_idx = e + 38  # decodes as mant * 2^(exp_idx - 48)
            if exp_idx < 0:
                mant, exp_idx = 0, 0
            elif exp_idx > 63:
                exp_idx = 63
        u16 = (mant & 1023) | ((exp_idx & 63) << 10)
        raw[i * 2 + 0] = u16 & 255
        raw[i * 2 + 1] = (u16 >> 8) & 255
    return _pack_wp_ascii(np.frombuffer(raw, dtype=np.uint8))


def export_all(
    ckpt_path: Path,
    bin_out: Path,
    vex_out: Path,
    vex_pkg: str = "gen8",
    model_label: str = "",
    *,
    v2_norm: bool = False,
    compact_wp: bool = False,
) -> None:
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    cfg = dict(ck["model_config"])
    sd = {k: v.detach().cpu().float().numpy() for k, v in ck["model_state_dict"].items()}

    d_model = int(cfg["d_model"])
    n_heads = int(cfg["n_heads"])
    n_layers = int(cfg["n_layers"])
    dim_ff = int(cfg["dim_ff"])
    token_dim = int(cfg["token_dim"])
    glob_dim = int(cfg["glob_dim"])
    pair_dim = int(cfg["pair_dim"])
    sel_extra_dim = int(cfg["sel_extra_dim"])
    num_pct = int(cfg["num_pct_buckets"])
    num_vq = int(cfg["num_val_queries"])
    max_sub = int(cfg["max_suborders"])
    per_layer_pair_bias = 1 if bool(cfg.get("per_layer_pair_bias", False)) else 0
    midgame_k_max = int(cfg.get("midgame_k_max", 2))
    opening_swap_t = float(ck.get("opening_swap_t", 10.0))

    linear_specs, ln_specs = build_specs(n_layers)

    # Collect linear weights transposed [in, out] + biases, LN gamma/beta, and extra vectors
    wlt: List[int] = []  # [in, out, wOff, bOff]
    w_chunks: List[np.ndarray] = []
    b_chunks: List[np.ndarray] = []
    w_off = 0
    b_off = 0
    for name, has_bias in linear_specs:
        w = sd[f"{name}.weight"]  # [out, in]
        n_out, n_in = int(w.shape[0]), int(w.shape[1])
        wt = np.ascontiguousarray(w.T, dtype=np.float32)  # [in, out]
        if has_bias:
            b = np.ascontiguousarray(sd[f"{name}.bias"], dtype=np.float32)
            assert b.shape == (n_out,)
        else:
            b = np.zeros(n_out, dtype=np.float32)
        wlt.extend([n_in, n_out, w_off, b_off])
        w_chunks.append(wt.ravel())
        b_chunks.append(b.ravel())
        w_off += n_in * n_out
        b_off += n_out

    all_w = np.concatenate(w_chunks, axis=0)
    all_b = np.concatenate(b_chunks, axis=0)
    ln_g = np.concatenate([sd[f"{n}.weight"].ravel() for n in ln_specs], axis=0).astype(np.float32)
    ln_b = np.concatenate([sd[f"{n}.bias"].ravel() for n in ln_specs], axis=0).astype(np.float32)

    cls_token = sd["cls_token"].ravel().astype(np.float32)
    w_cls_to_ent = sd["w_cls_to_ent"].ravel().astype(np.float32)
    w_ent_to_cls = sd["w_ent_to_cls"].ravel().astype(np.float32)
    step_gate_bias = sd["step_gate_bias"].ravel().astype(np.float32)
    sec_fleet_bias = float(sd["sec_fleet_bias"].ravel()[0])
    step_emb = sd["step_emb.weight"].ravel().astype(np.float32)
    val_queries = sd["val_queries"].ravel().astype(np.float32)
    pair_mlp_h = int(sd["pair_mlp.0.weight"].shape[0])

    exp_bias_len = (n_layers * n_heads) if per_layer_pair_bias else n_heads
    assert w_cls_to_ent.size == exp_bias_len, f"w_cls_to_ent={w_cls_to_ent.size} != {exp_bias_len}"
    assert w_ent_to_cls.size == exp_bias_len, f"w_ent_to_cls={w_ent_to_cls.size} != {exp_bias_len}"

    # 1. Write exact float32 binary for C++17 (G8W2 for Gen 8.5/8.6; G8W3 adds feature_flags for v2_norm/Hydra)
    bin_out.parent.mkdir(parents=True, exist_ok=True)
    with open(bin_out, "wb") as f:
        if v2_norm:
            feature_flags = 1
            f.write(b"G8W3")
            f.write(
                struct.pack(
                    "<15if",
                    d_model,
                    n_heads,
                    n_layers,
                    dim_ff,
                    token_dim,
                    glob_dim,
                    pair_dim,
                    sel_extra_dim,
                    num_pct,
                    num_vq,
                    max_sub,
                    len(linear_specs),
                    per_layer_pair_bias,
                    midgame_k_max,
                    feature_flags,
                    opening_swap_t,
                )
            )
        else:
            f.write(b"G8W2")
            f.write(
                struct.pack(
                    "<14if",
                    d_model,
                    n_heads,
                    n_layers,
                    dim_ff,
                    token_dim,
                    glob_dim,
                    pair_dim,
                    sel_extra_dim,
                    num_pct,
                    num_vq,
                    max_sub,
                    len(linear_specs),
                    per_layer_pair_bias,
                    midgame_k_max,
                    opening_swap_t,
                )
            )
        f.write(struct.pack("<4i", len(ln_specs), int(all_w.size), int(all_b.size), int(step_emb.size // d_model)))
        f.write(np.asarray(wlt, dtype=np.int32).tobytes())
        f.write(all_w.tobytes())
        f.write(all_b.tobytes())
        f.write(ln_g.tobytes())
        f.write(ln_b.tobytes())
        f.write(cls_token.tobytes())
        f.write(w_cls_to_ent.tobytes())
        f.write(w_ent_to_cls.tobytes())
        f.write(step_gate_bias.tobytes())
        f.write(struct.pack("<f", sec_fleet_bias))
        f.write(step_emb.tobytes())
        f.write(val_queries.tobytes())

    # 2. Quantize linear weights (group size 16, symmetric int8 packed 3 bytes per float) for VEX
    q_bytes = np.zeros(all_w.size, dtype=np.uint8)
    wsc: List[float] = []
    max_q_err = 0.0
    for k in range(len(linear_specs)):
        n_in, n_out, wo, _ = wlt[k * 4 : k * 4 + 4]
        cnt = n_in * n_out
        ng = (cnt + GSIZE - 1) // GSIZE
        for g in range(ng):
            s = wo + g * GSIZE
            e = min(wo + cnt, s + GSIZE)
            blk = all_w[s:e]
            mx = float(np.max(np.abs(blk)))
            sc = mx / 127.0 if mx > 0.0 else 1.0
            wsc.append(sc)
            q = np.clip(np.round(blk / sc), -127, 127).astype(np.int32)
            q_bytes[s:e] = (q + 128).astype(np.uint8)
            deq = q.astype(np.float32) * sc
            err = float(np.max(np.abs(blk - deq)))
            if err > max_q_err:
                max_q_err = err

    pad = (3 - (q_bytes.size % 3)) % 3
    q_padded = np.concatenate([q_bytes, np.zeros(pad, dtype=np.uint8)]) if pad else q_bytes
    q3 = q_padded.reshape(-1, 3).astype(np.int64)
    wp_ints = q3[:, 0] + q3[:, 1] * 256 + q3[:, 2] * 65536

    total_params = sum(int(v.size) for v in sd.values())
    if not model_label:
        if per_layer_pair_bias:
            model_label = f"aclaybrook_gen8.6 (a93bb71, {total_params // 1000}K)"
        else:
            model_label = f"aclaybrook_gen8.5_lean_v3 (099e192, {total_params // 1000}K)"

    vex_out.parent.mkdir(parents=True, exist_ok=True)
    wp_line = (
        f'const WP = "{_pack_wp_ascii(q_bytes)}"'
        if compact_wp
        else ("var WP = []float{" + ",".join(str(int(x)) for x in wp_ints) + "}")
    )
    wsc_line = (
        f'const WSC_P = "{_pack_wsc_ascii(wsc)}"'
        if compact_wp
        else ("var WSC = []float{" + _fmt_float_list(np.asarray(wsc, dtype=np.float32)) + "}")
    )
    hdr_desc = "compact string-packed weights+scales" if compact_wp else "weights"
    lines = [
        f"package {vex_pkg}",
        "",
        f"// Auto-generated by export_gen8_weights.py ({hdr_desc}) from {ckpt_path.name} ({total_params:,} params).",
        "// Do not edit by hand.",
        f'const MODEL_LABEL = "{model_label}"',
        f"const D = {d_model}",
        f"const HEADS = {n_heads}",
        f"const LAYERS = {n_layers}",
        f"const FFN = {dim_ff}",
        f"const TOK_DIM = {token_dim}",
        f"const GLOB_DIM = {glob_dim}",
        f"const PAIR_DIM = {pair_dim}",
        f"const PAIR_MLP_H = {pair_mlp_h}",
        f"const PER_LAYER_PAIR_BIAS = {'true' if per_layer_pair_bias else 'false'}",
        f"const MIDGAME_K_MAX = {midgame_k_max}",
        f"const USE_V2_NORM = {'true' if v2_norm else 'false'}",
        f"const SEL_EX_DIM = {sel_extra_dim}",
        f"const NPCT = {num_pct}",
        f"const NVALQ = {num_vq}",
        f"const MAX_SUB = {max_sub}",
        f"const OPEN_SWAP_T = {_fmt_float(opening_swap_t)}",
        f"const GSIZE = {GSIZE}",
        f"const WTOTAL = {int(all_w.size)}",
        f"const SEC_FLEET_BIAS = {_fmt_float(sec_fleet_bias)}",
        "",
        "var WLT = []float{" + ",".join(str(x) for x in wlt) + "}",
        wsc_line,
        "var WB = []float{" + _fmt_float_list(all_b) + "}",
        "var LNG = []float{" + _fmt_float_list(ln_g) + "}",
        "var LNB = []float{" + _fmt_float_list(ln_b) + "}",
        "var CLS_TOK = []float{" + _fmt_float_list(cls_token) + "}",
        "var W_CLS2ENT = []float{" + _fmt_float_list(w_cls_to_ent) + "}",
        "var W_ENT2CLS = []float{" + _fmt_float_list(w_ent_to_cls) + "}",
        "var STEP_GATE_B = []float{" + _fmt_float_list(step_gate_bias) + "}",
        "var STEP_EMB = []float{" + _fmt_float_list(step_emb) + "}",
        "var VAL_Q = []float{" + _fmt_float_list(val_queries) + "}",
        wp_line,
        "",
    ]
    vex_out.write_text("\n".join(lines), encoding="utf-8")

    print(
        f"Exported {model_label}: bin={bin_out} ({bin_out.stat().st_size:,} B), "
        f"vex={vex_out} ({vex_out.stat().st_size:,} B, groups={len(wsc)}, max_q_err={max_q_err:.6f})"
    )


def main() -> None:
    repo = Path(__file__).resolve().parents[3]
    weights_dir = repo / "galcon_bot_arena" / "bots" / "aclaybrook" / "weights"
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, default=weights_dir / "gen8_5_lean_v3_099e192.pt")
    p.add_argument("--bin-out", type=Path, default=repo / "bot_suite" / "shared" / "gen8_cpp" / "gen8_weights.bin")
    p.add_argument(
        "--vex-out",
        type=Path,
        default=repo / "bot_suite" / "aclaybrook_gen8_5_lean_v3_pure" / "vex" / "gen8w.vex",
    )
    p.add_argument("--vex-pkg", type=str, default="gen8")
    p.add_argument("--label", type=str, default="")
    p.add_argument("--v2-norm", action="store_true", help="Emit G8W3 + USE_V2_NORM=true (AClaybrook d29f288+ / Hydra)")
    p.add_argument("--compact-wp", action="store_true", help="Emit 4-char ASCII string-packed const WP (zero VEX heap)")
    args = p.parse_args()
    export_all(
        args.ckpt,
        args.bin_out,
        args.vex_out,
        args.vex_pkg,
        args.label,
        v2_norm=bool(args.v2_norm),
        compact_wp=bool(args.compact_wp),
    )


if __name__ == "__main__":
    main()
