#!/usr/bin/env python3
"""Export AClaybrook Gen 8.5 Lean v3 (`checkpoints/galcon_gen8_pure.pt`) weights to:
  1. `bot_suite/shared/gen8_cpp/gen8_weights.bin` (exact float32 binary for standalone C++17)
  2. `bot_suite/aclaybrook_gen8_5_lean_v3_pure/vex/gen8w.vex` (int8 16-group packed pure-VEX weights)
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

LINEAR_SPECS: List[Tuple[str, bool]] = [
    ("tok_in.0", True),
    ("tok_in.3", True),
    ("glob_in.0", True),
    ("glob_in.3", True),
    ("pair_mlp.0", True),
    ("pair_mlp.2", True),
    ("layers.0.qkv", True),
    ("layers.0.out_proj", True),
    ("layers.0.ffn.w_gate_up", True),
    ("layers.0.ffn.w_down", True),
    ("layers.1.qkv", True),
    ("layers.1.out_proj", True),
    ("layers.1.ffn.w_gate_up", True),
    ("layers.1.ffn.w_down", True),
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

LN_SPECS: List[str] = [
    "tok_in.1",
    "glob_in.1",
    "layers.0.norm1",
    "layers.0.norm2",
    "layers.1.norm1",
    "layers.1.norm2",
    "final_norm",
    "val_wdl_head.1",
]


def _fmt_float(v: float) -> str:
    if v == 0.0:
        return "0"
    s = f"{float(v):.7g}"
    return s


def _fmt_float_list(arr: np.ndarray) -> str:
    return ",".join(_fmt_float(float(x)) for x in arr.ravel())


def export_all(ckpt_path: Path, bin_out: Path, vex_out: Path, vex_pkg: str = "gen8") -> None:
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
    opening_swap_t = float(ck.get("opening_swap_t", 10.0))

    assert (d_model, n_heads, n_layers, dim_ff) == (96, 4, 2, 192), f"Unexpected config: {cfg}"

    # Collect linear weights transposed [in, out] + biases, LN gamma/beta, and extra vectors
    wlt: List[int] = []  # [in, out, wOff, bOff]
    w_chunks: List[np.ndarray] = []
    b_chunks: List[np.ndarray] = []
    w_off = 0
    b_off = 0
    for name, has_bias in LINEAR_SPECS:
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
    ln_g = np.concatenate([sd[f"{n}.weight"].ravel() for n in LN_SPECS], axis=0).astype(np.float32)
    ln_b = np.concatenate([sd[f"{n}.bias"].ravel() for n in LN_SPECS], axis=0).astype(np.float32)

    cls_token = sd["cls_token"].ravel().astype(np.float32)
    w_cls_to_ent = sd["w_cls_to_ent"].ravel().astype(np.float32)
    w_ent_to_cls = sd["w_ent_to_cls"].ravel().astype(np.float32)
    step_gate_bias = sd["step_gate_bias"].ravel().astype(np.float32)
    sec_fleet_bias = float(sd["sec_fleet_bias"].ravel()[0])
    step_emb = sd["step_emb.weight"].ravel().astype(np.float32)
    val_queries = sd["val_queries"].ravel().astype(np.float32)

    # 1. Write exact float32 binary for C++17
    bin_out.parent.mkdir(parents=True, exist_ok=True)
    with open(bin_out, "wb") as f:
        f.write(b"G8W1")
        f.write(
            struct.pack(
                "<12if",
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
                len(LINEAR_SPECS),
                opening_swap_t,
            )
        )
        f.write(struct.pack("<4i", len(LN_SPECS), int(all_w.size), int(all_b.size), int(step_emb.size // d_model)))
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
    for k in range(len(LINEAR_SPECS)):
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

    # Pack 3 uint8s into one exact integer float (< 2^24 = 16,777,216)
    pad = (3 - (q_bytes.size % 3)) % 3
    if pad:
        q_padded = np.concatenate([q_bytes, np.zeros(pad, dtype=np.uint8)])
    else:
        q_padded = q_bytes
    q3 = q_padded.reshape(-1, 3).astype(np.int64)
    wp_ints = q3[:, 0] + q3[:, 1] * 256 + q3[:, 2] * 65536

    vex_out.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"package {vex_pkg}",
        "",
        "// Auto-generated by export_gen8_weights.py from AClaybrook/galcon@099e192",
        "// checkpoint checkpoints/galcon_gen8_pure.pt (Gen 8.5 Lean v3, 408,924 params).",
        "// Do not edit by hand.",
        'const MODEL_LABEL = "aclaybrook_gen8.5_lean_v3 (099e192, 409K)"',
        f"const D = {d_model}",
        f"const HEADS = {n_heads}",
        f"const LAYERS = {n_layers}",
        f"const FFN = {dim_ff}",
        f"const TOK_DIM = {token_dim}",
        f"const GLOB_DIM = {glob_dim}",
        f"const PAIR_DIM = {pair_dim}",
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
        "var WSC = []float{" + _fmt_float_list(np.asarray(wsc, dtype=np.float32)) + "}",
        "var WB = []float{" + _fmt_float_list(all_b) + "}",
        "var LNG = []float{" + _fmt_float_list(ln_g) + "}",
        "var LNB = []float{" + _fmt_float_list(ln_b) + "}",
        "var CLS_TOK = []float{" + _fmt_float_list(cls_token) + "}",
        "var W_CLS2ENT = []float{" + _fmt_float_list(w_cls_to_ent) + "}",
        "var W_ENT2CLS = []float{" + _fmt_float_list(w_ent_to_cls) + "}",
        "var STEP_GATE_B = []float{" + _fmt_float_list(step_gate_bias) + "}",
        "var STEP_EMB = []float{" + _fmt_float_list(step_emb) + "}",
        "var VAL_Q = []float{" + _fmt_float_list(val_queries) + "}",
        "var WP = []float{" + ",".join(str(int(x)) for x in wp_ints) + "}",
        "",
    ]
    vex_out.write_text("\n".join(lines), encoding="utf-8")

    print(f"Exported float32 binary: {bin_out} ({bin_out.stat().st_size:,} bytes)")
    print(f"Exported VEX int8 weights: {vex_out} ({vex_out.stat().st_size:,} bytes, groups={len(wsc)}, max_q_err={max_q_err:.6f})")


def main() -> None:
    repo = Path(__file__).resolve().parents[3]
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, default=Path("/home/evan/AClaybrook-galcon/checkpoints/galcon_gen8_pure.pt"))
    p.add_argument("--bin-out", type=Path, default=repo / "bot_suite" / "shared" / "gen8_cpp" / "gen8_weights.bin")
    p.add_argument(
        "--vex-out",
        type=Path,
        default=repo / "bot_suite" / "aclaybrook_gen8_5_lean_v3_pure" / "vex" / "gen8w.vex",
    )
    p.add_argument("--vex-pkg", type=str, default="gen8")
    args = p.parse_args()
    export_all(args.ckpt, args.bin_out, args.vex_out, args.vex_pkg)


if __name__ == "__main__":
    main()
