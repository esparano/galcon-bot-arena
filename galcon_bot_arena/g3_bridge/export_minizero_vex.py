"""Export a MiniZero GalconEntityTransformerNetwork TorchScript checkpoint (.pt) to pure VEX.

Generates:
  - <out_dir>/mzw.vex              : int8 group-quantized weights (3 bytes/float, group size 16)
  - <out_dir>/mznet_parity_test.vex: optional vexigo test suite verifying exact parity with PyTorch

Usage (from Windows or WSL):
    python -m galcon_bot_arena.g3_bridge.export_minizero_vex \
        --model \\\\wsl.localhost\\Ubuntu\\home\\evan\\minizero_runs\\exp_6p_entity_tf_64d_redir_pct5\\model\\weight_iter_450000.pt \
        --out g3_mod/mznet \
        --parity
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

GROUP_SIZE = 16


def _fmt_float(v: float) -> str:
    if abs(v) < 1e-35:
        return "0"
    return f"{float(v):.7g}"


def _quantize_groups(flat_w: np.ndarray, group_size: int = GROUP_SIZE) -> Tuple[np.ndarray, np.ndarray]:
    """Quantize a 1D float32 array into uint8 (offset +128) with one float32 scale per group_size elements."""
    n = int(flat_w.size)
    n_groups = (n + group_size - 1) // group_size
    padded_n = n_groups * group_size
    if padded_n != n:
        buf = np.zeros(padded_n, dtype=np.float32)
        buf[:n] = flat_w
    else:
        buf = flat_w.astype(np.float32, copy=False)

    blocks = buf.reshape(n_groups, group_size)
    max_abs = np.max(np.abs(blocks), axis=1)
    scales = np.where(max_abs > 0.0, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.rint(blocks / scales[:, None]).clip(-127, 127).astype(np.int32) + 128
    return q.reshape(-1)[:n].astype(np.uint8), scales


def _pack_u8_to_vex_str(u8: np.ndarray) -> str:
    """Pack uint8 bytes into VEX 6-bit printable ASCII (35..99 skipping '\\'=92; 4 chars per 3 bytes).

    Matches ``mznet.vex`` ``wpChar``/``wpByte``:
      - ``b0 = c0 | ((c1 & 3) << 6)``
      - ``b1 = (c1 >> 2) | ((c2 & 15) << 4)``
      - ``b2 = (c2 >> 4) | (c3 << 2)``
    """
    n = int(u8.size)
    rem = n % 3
    if rem:
        pad = np.zeros(3 - rem, dtype=np.uint8)
        u8 = np.concatenate([u8, pad])
    tri = u8.reshape(-1, 3).astype(np.uint32)
    b0, b1, b2 = tri[:, 0], tri[:, 1], tri[:, 2]
    c0 = b0 & 63
    c1 = (b0 >> 6) | ((b1 & 15) << 2)
    c2 = (b1 >> 4) | ((b2 & 3) << 4)
    c3 = b2 >> 2
    vals = np.stack([c0, c1, c2, c3], axis=1).reshape(-1)
    ascii_codes = vals + 35
    ascii_codes = np.where(ascii_codes >= 92, ascii_codes + 1, ascii_codes).astype(np.uint8)
    return ascii_codes.tobytes().decode("ascii")


def _encode_scales_u16(scales: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Encode positive float32 scales into 16-bit (exp6 << 10) | mant10 matching gen87dsoup3w.vex."""
    s = np.asarray(scales, dtype=np.float64)
    u16 = np.zeros(s.size, dtype=np.uint16)
    dec = np.zeros(s.size, dtype=np.float32)
    for i, val in enumerate(s):
        if val <= 0.0:
            continue
        e_raw = int(math.floor(math.log2(val))) - 9 + 48
        e = max(0, min(63, e_raw))
        m = int(round(val / (2.0 ** (e - 48))))
        if m >= 1024:
            if e < 63:
                e += 1
                m = int(round(val / (2.0 ** (e - 48))))
            else:
                m = 1023
        m = max(0, min(1023, m))
        u16[i] = (e << 10) | m
        dec[i] = float(m) * (2.0 ** (e - 48))
    return u16, dec


def _pack_u16_base85(u16: np.ndarray) -> str:
    """Pack uint16 array into Base-85 printable ASCII (35..120 skipping '\\'=92; 5 chars per 2 u16)."""
    n = int(u16.size)
    if n % 2:
        u16 = np.concatenate([u16, np.zeros(1, dtype=np.uint16)])
    pairs = u16.reshape(-1, 2).astype(np.uint64)
    vals = pairs[:, 0] | (pairs[:, 1] << 16)
    chars = np.empty((vals.size, 5), dtype=np.uint8)
    rem = vals.copy()
    for pos in range(4, -1, -1):
        d = (rem % 85).astype(np.uint8)
        rem //= 85
        code = d + 35
        chars[:, pos] = np.where(code >= 92, code + 1, code)
    return chars.reshape(-1).tobytes().decode("ascii")


def _extract_layers(sd: Dict[str, torch.Tensor]) -> Tuple[
    Dict[str, int],
    List[Tuple[np.ndarray, np.ndarray]],
    List[Tuple[np.ndarray, np.ndarray]],
    List[float],
]:
    """Extract linear weights (transposed to [in, out]), LayerNorm params, and ALiBi slopes."""
    planet_w0 = sd["planet_in.0.weight"].detach().cpu().float().numpy()  # (D, PF)
    d_model = int(planet_w0.shape[0])
    planet_feat_dim = int(planet_w0.shape[1])
    fleet_feat_dim = int(sd["fleet_in.0.weight"].shape[1])
    edge_hidden = int(sd["pp_edge_enc.0.weight"].shape[0])
    is_multiselect = "ms_target_head.glob_proj.weight" in sd

    # Support both standard BipartiteEntityLayer (layers.*) and FastBipartiteTrunk (fast_trunk.*)
    is_fast = "fast_trunk.pp_bias_proj.weight" in sd
    layer_prefix = "fast_trunk.layers" if is_fast else "layers"

    num_layers = 0
    while f"{layer_prefix}.{num_layers}.attn_p2p.out_proj.weight" in sd:
        num_layers += 1
    assert num_layers > 0, "Could not detect any transformer layers in state_dict"

    if is_fast:
        num_heads = int(sd["fast_trunk.pp_dist_slope"].shape[2])
    else:
        num_heads = int(sd["layers.0.attn_p2p.edge_bias.weight"].shape[0])
    head_dim = d_model // num_heads
    ffn_dim = int(sd[f"{layer_prefix}.0.ffn_p.fc1.weight"].shape[0])
    q_scale = 1.0 / math.sqrt(float(head_dim))

    if is_multiselect:
        policy_ch = 0
        embed_dim = 0
        pass_hidden = 0
        ms_hidden = int(sd["ms_target_head.pass_fc1.weight"].shape[0])
        num_send_pcts = int(sd["ms_pct_head.out_fc.weight"].shape[0])
        pct_hidden = ms_hidden
        has_redirect = True
        ms_fleet_bias = float(sd["ms_sel_head.fleet_bias"].detach().cpu().float().reshape(-1)[0].item())
    else:
        policy_ch = int(sd["p_policy_proj.weight"].shape[0])
        embed_dim = int(sd["send_src_proj.weight"].shape[0])
        pass_hidden = int(sd["pass_fc1.weight"].shape[0])
        ms_hidden = 0
        has_pct_head = "pct_head.out_fc.weight" in sd
        num_send_pcts = int(sd["pct_head.out_fc.weight"].shape[0]) if has_pct_head else 1
        pct_hidden = int(sd["pct_head.src_fc.weight"].shape[0]) if has_pct_head else 0
        has_redirect = "redir_src_proj.weight" in sd
        ms_fleet_bias = 0.0

    val_hidden = int(sd["val_fc1.weight"].shape[0]) if "val_fc1.weight" in sd else 0
    ent_ch = planet_feat_dim + 3
    feat_ver = {63: 2, 65: 3, 78: 4, 88: 5, 74: 6}.get(ent_ch, 1)
    pp_edge_dim = int(sd["pp_edge_enc.0.weight"].shape[1])
    buckets = 0 if feat_ver >= 2 else (planet_feat_dim - 13) // 2

    meta: Dict[str, object] = {
        "D": d_model,
        "HEADS": num_heads,
        "LAYERS": num_layers,
        "FFN": ffn_dim,
        "EH": edge_hidden,
        "PF": planet_feat_dim,
        "FF": fleet_feat_dim,
        "PP_EDGE": pp_edge_dim,
        "FEAT_VER": feat_ver,
        "PCH": policy_ch,
        "EMB": embed_dim,
        "PASSH": pass_hidden,
        "NPCT": num_send_pcts,
        "PCTH": pct_hidden,
        "REDIR": 1 if has_redirect else 0,
        "BUCKETS": buckets,
        "MS": 1 if is_multiselect else 0,
        "MSH": ms_hidden,
        "ALLOW_JOINT": 1,
        "MS_FLEET_BIAS": ms_fleet_bias,
        "VALH": val_hidden,
        "VAL_LIN": -1,
        "VAL_LN": -1,
    }

    linears: List[Tuple[np.ndarray, np.ndarray]] = []

    def add_lin_arr(w_oi: np.ndarray, b_arr: Optional[np.ndarray] = None, scale_cols: Optional[Tuple[int, int, float]] = None) -> None:
        w_io = np.ascontiguousarray(w_oi.T, dtype=np.float32)  # [in, out]
        if scale_cols is not None:
            c0, c1, s = scale_cols
            w_io[:, c0:c1] *= float(s)
        if b_arr is not None:
            b = b_arr.astype(np.float32, copy=True)
            if scale_cols is not None:
                c0, c1, s = scale_cols
                b[c0:c1] *= float(s)
        else:
            b = np.zeros(w_io.shape[1], dtype=np.float32)
        linears.append((w_io, b))

    def add_lin(w_key: str, b_key: Optional[str], scale_cols: Optional[Tuple[int, int, float]] = None) -> None:
        w_oi = sd[w_key].detach().cpu().float().numpy()  # [out, in]
        b_arr = sd[b_key].detach().cpu().float().numpy() if (b_key is not None and b_key in sd) else None
        add_lin_arr(w_oi, b_arr, scale_cols=scale_cols)

    # 0..5: input & edge encoders
    add_lin("planet_in.0.weight", "planet_in.0.bias")
    add_lin("planet_in.3.weight", "planet_in.3.bias")
    add_lin("fleet_in.0.weight", "fleet_in.0.bias")
    add_lin("fleet_in.3.weight", "fleet_in.3.bias")
    add_lin("pp_edge_enc.0.weight", "pp_edge_enc.0.bias")
    add_lin("fp_edge_enc.0.weight", "fp_edge_enc.0.bias")

    # 6 + l*15: BipartiteEntityLayers (15 linears each; FastBipartiteTrunk slices precomputed bias proj per layer)
    slopes: List[float] = []
    if is_fast:
        pp_bias_all = sd["fast_trunk.pp_bias_proj.weight"].detach().cpu().float().numpy()  # (L*H, EH)
        fp_bias_all = sd["fast_trunk.fp_bias_proj.weight"].detach().cpu().float().numpy()  # (2*L*H, EH)
        lh = num_layers * num_heads
        pf_slopes_all = F.softplus(sd["fast_trunk.pf_dist_slope"].detach().cpu().float())  # (1, L, H, 1, 1)
        pp_slopes_all = F.softplus(sd["fast_trunk.pp_dist_slope"].detach().cpu().float())
        fp_slopes_all = F.softplus(sd["fast_trunk.fp_dist_slope"].detach().cpu().float())

    for l in range(num_layers):
        p = f"{layer_prefix}.{l}"
        # attn_f2p (Fleets -> Planets, uses b_pf = second half of fp_bias_proj)
        add_lin(f"{p}.attn_f2p.q_proj.weight", None, scale_cols=(0, d_model, q_scale))
        add_lin(f"{p}.attn_f2p.kv_proj.weight", None)
        if is_fast:
            add_lin_arr(fp_bias_all[lh + l * num_heads : lh + (l + 1) * num_heads])
        else:
            add_lin(f"{p}.attn_f2p.edge_bias.weight", None)
        add_lin(f"{p}.attn_f2p.out_proj.weight", f"{p}.attn_f2p.out_proj.bias")
        # attn_p2p (Planets <-> Planets)
        add_lin(f"{p}.attn_p2p.qkv.weight", None, scale_cols=(0, d_model, q_scale))
        if is_fast:
            add_lin_arr(pp_bias_all[l * num_heads : (l + 1) * num_heads])
        else:
            add_lin(f"{p}.attn_p2p.edge_bias.weight", None)
        add_lin(f"{p}.attn_p2p.out_proj.weight", f"{p}.attn_p2p.out_proj.bias")
        # ffn_p
        add_lin(f"{p}.ffn_p.fc1.weight", f"{p}.ffn_p.fc1.bias")
        add_lin(f"{p}.ffn_p.fc2.weight", f"{p}.ffn_p.fc2.bias")
        # attn_p2f (Planets -> Fleets, uses b_fp = first half of fp_bias_proj)
        add_lin(f"{p}.attn_p2f.q_proj.weight", None, scale_cols=(0, d_model, q_scale))
        add_lin(f"{p}.attn_p2f.kv_proj.weight", None)
        if is_fast:
            add_lin_arr(fp_bias_all[l * num_heads : (l + 1) * num_heads])
        else:
            add_lin(f"{p}.attn_p2f.edge_bias.weight", None)
        add_lin(f"{p}.attn_p2f.out_proj.weight", f"{p}.attn_p2f.out_proj.bias")
        # ffn_f
        add_lin(f"{p}.ffn_f.fc1.weight", f"{p}.ffn_f.fc1.bias")
        add_lin(f"{p}.ffn_f.fc2.weight", f"{p}.ffn_f.fc2.bias")

        if is_fast:
            slopes.extend(pf_slopes_all[0, l, :, 0, 0].reshape(-1).tolist())
            slopes.extend(pp_slopes_all[0, l, :, 0, 0].reshape(-1).tolist())
            slopes.extend(fp_slopes_all[0, l, :, 0, 0].reshape(-1).tolist())
        else:
            for sub in ("attn_f2p", "attn_p2p", "attn_p2f"):
                sl = F.softplus(sd[f"{p}.{sub}.dist_slope"].detach().cpu().float()).reshape(-1).tolist()
                slopes.extend(sl)

    # Policy & pct heads (base KH = 6 + num_layers * 15)
    if is_multiselect:
        # Target-first multi-select heads:
        # kh+0..5: ms_target_head (glob_proj, pass_fc1, pass_fc2, tgt_p_fc, tgt_g_fc, tgt_out)
        add_lin("ms_target_head.glob_proj.weight", "ms_target_head.glob_proj.bias")
        add_lin("ms_target_head.pass_fc1.weight", "ms_target_head.pass_fc1.bias")
        add_lin("ms_target_head.pass_fc2.weight", "ms_target_head.pass_fc2.bias")
        add_lin("ms_target_head.tgt_p_fc.weight", None)
        add_lin("ms_target_head.tgt_g_fc.weight", "ms_target_head.tgt_g_fc.bias")
        add_lin("ms_target_head.tgt_out.weight", "ms_target_head.tgt_out.bias")
        # kh+6..10: ms_sel_head (own_fc, tgt_fc, prod_fc, extra_fc, out_fc)
        add_lin("ms_sel_head.own_fc.weight", None)
        add_lin("ms_sel_head.tgt_fc.weight", "ms_sel_head.tgt_fc.bias")
        add_lin("ms_sel_head.prod_fc.weight", None)
        add_lin("ms_sel_head.extra_fc.weight", None)
        add_lin("ms_sel_head.out_fc.weight", "ms_sel_head.out_fc.bias")
        # kh+11..14: ms_pct_head (glob_fc, tgt_fc, sel_fc, out_fc)
        add_lin("ms_pct_head.glob_fc.weight", None)
        add_lin("ms_pct_head.tgt_fc.weight", "ms_pct_head.tgt_fc.bias")
        add_lin("ms_pct_head.sel_fc.weight", None)
        add_lin("ms_pct_head.out_fc.weight", "ms_pct_head.out_fc.bias")
    else:
        add_lin("p_policy_proj.weight", "p_policy_proj.bias")
        add_lin("send_src_proj.weight", "send_src_proj.bias")
        add_lin("send_dst_proj.weight", "send_dst_proj.bias")
        add_lin("send_src_bias.weight", "send_src_bias.bias")
        add_lin("send_dst_bias.weight", "send_dst_bias.bias")
        add_lin("send_edge_out.weight", "send_edge_out.bias")
        add_lin("f_policy_proj.weight", "f_policy_proj.bias")
        add_lin("redir_src_proj.weight", "redir_src_proj.bias")
        add_lin("redir_dst_proj.weight", "redir_dst_proj.bias")
        add_lin("redir_src_bias.weight", "redir_src_bias.bias")
        add_lin("redir_dst_bias.weight", "redir_dst_bias.bias")
        add_lin("redir_edge_out.weight", "redir_edge_out.bias")
        add_lin("pass_fc1.weight", "pass_fc1.bias")
        add_lin("pass_fc2.weight", "pass_fc2.bias")
        if has_pct_head:
            add_lin("pct_head.src_fc.weight", None)
            add_lin("pct_head.dst_fc.weight", None)
            add_lin("pct_head.glob_fc.weight", "pct_head.glob_fc.bias")
            add_lin("pct_head.edge_fc.weight", None)
            add_lin("pct_head.out_fc.weight", "pct_head.out_fc.bias")

    # Value head (appended at end so all policy linear indices remain unchanged)
    if val_hidden > 0:
        meta["VAL_LIN"] = len(linears)
        add_lin("val_fc1.weight", "val_fc1.bias")
        add_lin("val_fc2.weight", "val_fc2.bias")

    # LayerNorms
    lns: List[Tuple[np.ndarray, np.ndarray]] = []

    def add_ln(prefix: str) -> None:
        g = sd[f"{prefix}.weight"].detach().cpu().float().numpy().astype(np.float32)
        b = sd[f"{prefix}.bias"].detach().cpu().float().numpy().astype(np.float32)
        lns.append((g, b))

    add_ln("planet_in.1")
    add_ln("fleet_in.1")
    for l in range(num_layers):
        p = f"{layer_prefix}.{l}"
        add_ln(f"{p}.norm_p_f2p")
        add_ln(f"{p}.norm_f_f2p")
        add_ln(f"{p}.norm_p_self")
        add_ln(f"{p}.ffn_p.norm")
        add_ln(f"{p}.norm_f_p2f")
        add_ln(f"{p}.norm_p_p2f")
        add_ln(f"{p}.ffn_f.norm")
    add_ln("final_norm_p")
    add_ln("final_norm_f")
    if is_multiselect:
        add_ln("ms_target_head.glob_norm")
    else:
        add_ln("p_policy_norm")
        add_ln("f_policy_norm")
        add_ln("pass_norm")
    if val_hidden > 0:
        meta["VAL_LN"] = len(lns)
        add_ln("val_norm")

    return meta, linears, lns, slopes


def export_model_to_vex(
    model_path: Path,
    out_dir: Path,
    *,
    write_parity_test: bool = False,
    model_label: str = "exp_6p_entity_tf_64d_redir_pct5",
    slot_suffix: str = "",
    out_filename: Optional[str] = None,
    feature_version: Optional[int] = None,
) -> Path:
    m = torch.jit.load(str(model_path), map_location="cpu")
    m.eval()
    sd = m.state_dict()
    meta, linears, lns, slopes = _extract_layers(sd)
    if feature_version is not None and int(feature_version) > 0:
        meta["FEAT_VER"] = int(feature_version)
    elif hasattr(m, "get_feature_version"):
        fv = int(m.get_feature_version())
        if fv > 0:
            meta["FEAT_VER"] = fv

    wlt: List[int] = []  # [in, out, wOff, bOff]
    wso: List[int] = []  # scale offset per layer
    all_u8: List[np.ndarray] = []
    all_sc: List[np.ndarray] = []
    all_b: List[np.ndarray] = []
    w_off = 0
    b_off = 0
    s_off = 0

    for w_io, b in linears:
        ni, no = int(w_io.shape[0]), int(w_io.shape[1])
        q_u8, sc = _quantize_groups(w_io.reshape(-1), GROUP_SIZE)
        wlt.extend([ni, no, w_off, b_off])
        wso.append(s_off)
        all_u8.append(q_u8)
        all_sc.append(sc)
        all_b.append(b)
        w_off += ni * no
        b_off += no
        s_off += int(sc.size)

    flat_u8 = np.concatenate(all_u8)
    packed_wp_str = _pack_u8_to_vex_str(flat_u8)
    flat_sc_arr = np.concatenate(all_sc)
    sc_u16, _sc_dec = _encode_scales_u16(flat_sc_arr)
    packed_wsc_str = _pack_u16_base85(sc_u16)
    flat_b = np.concatenate(all_b).tolist()

    ln_tab: List[int] = []  # [dim, off]
    flat_ln: List[float] = []
    ln_off = 0
    for g, b in lns:
        dim = int(g.size)
        ln_tab.extend([dim, ln_off])
        flat_ln.extend(g.tolist())
        flat_ln.extend(b.tolist())
        ln_off += 2 * dim

    out_dir.mkdir(parents=True, exist_ok=True)
    sfx = slot_suffix.strip()
    if out_filename:
        mzw_path = out_dir / out_filename
    elif sfx:
        mzw_path = out_dir / f"mzw{sfx.lower()}.vex"
    else:
        mzw_path = out_dir / "mzw.vex"

    if sfx:
        lines = [
            "package mznet",
            "",
            f"// Auto-generated secondary weight pack by export_minizero_vex.py from {model_label} ({model_path.name}). Do not edit.",
            f"const HAS{sfx} = true",
            f'const MODEL_LABEL{sfx} = "{model_label}"',
            f"const FEAT_VER{sfx} = {meta['FEAT_VER']}",
            f"const D{sfx} = {meta['D']}",
            f"const HEADS{sfx} = {meta['HEADS']}",
            f"const LAYERS{sfx} = {meta['LAYERS']}",
            f"const FFN{sfx} = {meta['FFN']}",
            f"const EH{sfx} = {meta['EH']}",
            f"const MSH{sfx} = {meta['MSH']}",
            f"const PCTH{sfx} = {meta['PCTH']}",
            f"const VALH{sfx} = {meta['VALH']}",
            f"const VAL_LIN{sfx} = {meta['VAL_LIN']}",
            f"const VAL_LN{sfx} = {meta['VAL_LN']}",
            f"const MS_FLEET_BIAS{sfx} = {_fmt_float(float(meta['MS_FLEET_BIAS']))}",
            "",
            f"var WLT{sfx} = []float{{" + ",".join(str(x) for x in wlt) + "}",
            f"var LNT{sfx} = []float{{" + ",".join(str(x) for x in ln_tab) + "}",
            f'const WSC_P{sfx} = "{packed_wsc_str}"',
            f'const WP{sfx} = "{packed_wp_str}"',
            f"var WB{sfx} = []float{{" + ",".join(_fmt_float(x) for x in flat_b) + "}",
            f"var WLN{sfx} = []float{{" + ",".join(_fmt_float(x) for x in flat_ln) + "}",
            f"var WSLOPE{sfx} = []float{{" + ",".join(_fmt_float(x) for x in slopes) + "}",
            "",
        ]
    else:
        lines = [
            "package mznet",
            "",
            f"// Auto-generated by export_minizero_vex.py from {model_label} ({model_path.name}). Do not edit.",
            f'const MODEL_LABEL = "{model_label}"',
            f"const D = {meta['D']}",
            f"const HEADS = {meta['HEADS']}",
            f"const LAYERS = {meta['LAYERS']}",
            f"const FFN = {meta['FFN']}",
            f"const EH = {meta['EH']}",
            f"const PF = {meta['PF']}",
            f"const FF = {meta['FF']}",
            f"const PP_EDGE = {meta['PP_EDGE']}",
            f"const FEAT_VER = {meta['FEAT_VER']}",
            f"const PCH = {meta['PCH']}",
            f"const EMB = {meta['EMB']}",
            f"const PASSH = {meta['PASSH']}",
            f"const NPCT = {meta['NPCT']}",
            f"const PCTH = {meta['PCTH']}",
            f"const REDIR = {meta['REDIR']}",
            f"const BUCKETS = {meta['BUCKETS']}",
            f"const MS = {meta['MS']}",
            f"const MSH = {meta['MSH']}",
            f"const ALLOW_JOINT = {meta['ALLOW_JOINT']}",
            f"const MS_FLEET_BIAS = {_fmt_float(float(meta['MS_FLEET_BIAS']))}",
            f"const VALH = {meta['VALH']}",
            f"const VAL_LIN = {meta['VAL_LIN']}",
            f"const VAL_LN = {meta['VAL_LN']}",
            f"const GSIZE = {GROUP_SIZE}",
            f"const WTOTAL = {w_off}",
            "",
            "var WLT = []float{" + ",".join(str(x) for x in wlt) + "}",
            "var WSO = []float{" + ",".join(str(x) for x in wso) + "}",
            f'const WSC_P = "{packed_wsc_str}"',
            f'const WP = "{packed_wp_str}"',
            "var WB = []float{" + ",".join(_fmt_float(x) for x in flat_b) + "}",
            "var LNT = []float{" + ",".join(str(x) for x in ln_tab) + "}",
            "var WLN = []float{" + ",".join(_fmt_float(x) for x in flat_ln) + "}",
            "var WSLOPE = []float{" + ",".join(_fmt_float(x) for x in slopes) + "}",
            "",
        ]
    mzw_path.write_text("\n".join(lines), encoding="utf-8")

    if write_parity_test:
        test_name = f"mznet{sfx.lower()}_test.vex" if sfx else "mznet_test.vex"
        _write_parity_test(m, meta, out_dir / test_name, slot_suffix=sfx)

    return mzw_path


def _write_parity_test(
    model: torch.jit.ScriptModule,
    meta: Dict[str, int],
    test_path: Path,
    *,
    slot_suffix: str = "",
) -> None:
    """Generate deterministic PyTorch golden fixtures and a vexigo test verifying exact VEX parity."""
    # Build a dequantized clone matching the exact int8 group-quantized weights stored in mzw.vex
    def _dq_mat(w_oi: np.ndarray) -> np.ndarray:
        w_io = np.ascontiguousarray(w_oi.T, dtype=np.float32)
        q_u8, sc_raw = _quantize_groups(w_io.reshape(-1), GROUP_SIZE)
        _, sc = _encode_scales_u16(sc_raw)
        dq = np.zeros_like(w_io.reshape(-1))
        for g in range(len(sc)):
            i0 = g * GROUP_SIZE
            i1 = min(dq.size, i0 + GROUP_SIZE)
            dq[i0:i1] = (q_u8[i0:i1].astype(np.float32) - 128.0) * sc[g]
        return dq.reshape(w_io.shape).T.copy()

    q_sd = {k: v.clone() for k, v in model.state_dict().items()}
    for k, v in list(q_sd.items()):
        if v.ndim == 2 and k.endswith(".weight"):
            w_np = v.detach().cpu().float().numpy()
            if k in ("fast_trunk.pp_bias_proj.weight", "fast_trunk.fp_bias_proj.weight"):
                h = meta["HEADS"]
                dq_chunks = [_dq_mat(w_np[i : i + h]) for i in range(0, w_np.shape[0], h)]
                q_sd[k] = torch.from_numpy(np.concatenate(dq_chunks, axis=0))
            else:
                q_sd[k] = torch.from_numpy(_dq_mat(w_np))

    import io
    buf = io.BytesIO()
    torch.jit.save(model, buf)
    buf.seek(0)
    q_model = torch.jit.load(buf, map_location="cpu")
    q_model.load_state_dict(q_sd)
    if hasattr(q_model, "margin_utility_weight"):
        q_model.margin_utility_weight = 0.0
    q_model.eval()

    rng = np.random.RandomState(42)
    # Recover max_planets (64) and max_fleets_per_side (50) from input height
    n_tok = int(model.get_input_channel_height())
    n_ch = int(model.get_num_input_channels())
    ent_ch = n_ch - 2
    max_p = 64
    max_f = (n_tok - max_p) // 2
    assert max_p + 2 * max_f == n_tok

    cases_vex: List[str] = []
    # Case 0: 6p, 0 fleets (opening); Case 1: 6p, 3 own + 2 enemy fleets; Case 2: 12p, 4 own + 3 enemy fleets
    specs = [
        ("opening_6p_no_fleets", 6, 0, 0, 42),
        ("midgame_6p_fleets", 6, 3, 2, 43),
        ("midgame_10p_joint_ms", 10, 5, 3, 0),
        ("midgame_12p_fleets", 12, 4, 3, 44),
        ("midgame_20p_fleets", 20, 6, 4, 45),
    ]

    with torch.no_grad():
        for idx, (cname, P, F_own, F_ene, case_seed) in enumerate(specs):
            rng = np.random.RandomState(case_seed)
            state = torch.zeros((1, n_ch, n_tok, 1), dtype=torch.float32)
            state[0, ent_ch, :, 0] = 1.0  # P1 turn

            px_list, py_list, pr_list, pown_list, pships_list = [], [], [], [], []
            pfeat_flat: List[float] = []
            for i in range(P):
                px = float(rng.uniform(-0.6, 0.6))
                py = float(rng.uniform(-0.6, 0.6))
                pr = float(rng.uniform(0.25, 0.65))
                own = 1 if i < max(2, P // 3) else (2 if i < max(4, 2 * P // 3) else 0)
                ships = float(rng.uniform(5.0, 120.0))
                prod = float(rng.uniform(15.0, 100.0))
                px_list.append(px)
                py_list.append(py)
                pr_list.append(pr)
                pown_list.append(own)
                pships_list.append(ships)

                ch = np.zeros(ent_ch, dtype=np.float32)
                ch[0] = 1.0
                ch[1] = px
                ch[2] = py
                ch[3] = 1.0 if own == 1 else 0.0
                ch[4] = 1.0 if own == 2 else 0.0
                ch[5] = 1.0 if own == 0 else 0.0
                ch[6] = math.log1p(ships / 25.0) / 3.0
                ch[7] = ships / 400.0
                ch[8] = pr
                ch[9] = 0.25
                ch[10] = prod / 100.0
                ch[11] = prod / (P * 55.0)
                ch[12] = 0.52
                ch[13] = 0.48
                ch[14] = math.log(max(2, P)) / math.log(64.0)
                ch[15] = 0.35
                if int(meta["FEAT_VER"]) >= 2:
                    for c_i in range(16, ent_ch):
                        ch[c_i] = float(rng.uniform(-0.25, 0.45))
                else:
                    for b in range(meta["BUCKETS"]):
                        ch[16 + b] = float(rng.uniform(0.0, 0.4)) if F_own > 0 else 0.0
                        ch[16 + meta["BUCKETS"] + b] = float(rng.uniform(0.0, 0.4)) if F_ene > 0 else 0.0
                state[0, :ent_ch, i, 0] = torch.from_numpy(ch)
                pfeat_flat.extend(ch[3:ent_ch].tolist())

            fx_list, fy_list, fvx_list, fvy_list, ftgt_list = [], [], [], [], []
            ffeat_flat: List[float] = []

            def add_fleet(slot_offset: int, is_own: bool) -> None:
                fx = float(rng.uniform(-0.5, 0.5))
                fy = float(rng.uniform(-0.5, 0.5))
                tgt = int(rng.randint(0, P))
                dx = px_list[tgt] - fx
                dy = py_list[tgt] - fy
                d = math.hypot(dx, dy) + 1e-8
                vx, vy = dx / d, dy / d
                fships = float(rng.uniform(5.0, 60.0))
                eta = max(0.0, 4.0 * d - pr_list[tgt] - 0.15)
                fx_list.append(fx)
                fy_list.append(fy)
                fvx_list.append(vx)
                fvy_list.append(vy)
                ftgt_list.append(tgt)

                ch = np.zeros(ent_ch, dtype=np.float32)
                ch[0] = 1.0
                ch[1] = fx
                ch[2] = fy
                ch[3] = 1.0 if is_own else 0.0
                ch[4] = 0.0 if is_own else 1.0
                ch[5] = 0.0
                ch[6] = math.log1p(fships / 25.0) / 3.0
                ch[7] = fships / 400.0
                ch[8] = 0.15
                ch[9] = 0.25
                ch[10] = vx
                ch[11] = vy
                ch[12] = math.log1p(eta) / 3.0
                ch[13] = float(tgt)
                ch[14] = 1.0 if pown_list[tgt] == 1 else 0.0
                ch[15] = 1.0 if pown_list[tgt] == 2 else 0.0
                ch[16] = 1.0 if pown_list[tgt] == 0 else 0.0
                ch[17] = math.tanh((fships - pships_list[tgt]) / 50.0)
                ch[18] = 0.52
                ch[19] = 0.48
                state[0, :ent_ch, slot_offset, 0] = torch.from_numpy(ch)
                nf = np.concatenate([ch[3:10], ch[12:13], ch[14:20]])
                ffeat_flat.extend(nf.tolist())

            for s in range(F_own):
                add_fleet(max_p + s, True)
            for s in range(F_ene):
                add_fleet(max_p + max_f + s, False)

            out = q_model(state)
            logits = out["policy_logit"][0].cpu().numpy()
            val_expected = float(out["value"][0, 0].item())
            pass_logit = float(logits[0])
            pown_mine_f = [1.0 if o == 1 else 0.0 for o in pown_list]

            if int(meta["MS"]) == 1:
                tgt_logits = logits[1 : 1 + P]
                # Legal targets: PASS (0) + any planet j with >=1 legal source planet or own fleet
                best_tid = 0
                best_val = pass_logit
                for j in range(P):
                    has_src = any(
                        i != j and pown_list[i] == 1 and pships_list[i] >= 1.0
                        for i in range(P)
                    )
                    if not has_src and int(meta["REDIR"]) == 1:
                        has_src = any(ftgt_list[f] != j for f in range(F_own))
                    if has_src and float(tgt_logits[j]) > best_val:
                        best_val = float(tgt_logits[j])
                        best_tid = j + 1

                if best_tid == 0:
                    best_kind, best_dst, best_pct = 0, -1, 50
                    sel_planets: List[int] = []
                    sel_fleets: List[int] = []
                else:
                    best_kind = 3
                    best_dst = best_tid - 1
                    tgt_t = torch.tensor([[best_dst]], dtype=torch.long)
                    sel_logits = q_model.score_multiselect_sel(out["ms_feat"], tgt_t, P, F_own)[0, 0].cpu().numpy()
                    sel_planets = []
                    sel_fleets = []
                    best_sl = -1e30
                    best_is_f = False
                    best_idx = -1
                    for i in range(P):
                        if i == best_dst or pown_list[i] != 1 or pships_list[i] < 1.0:
                            continue
                        v = float(sel_logits[i])
                        if v > 0.0:
                            sel_planets.append(i)
                        if v > best_sl:
                            best_sl = v
                            best_is_f = False
                            best_idx = i
                    if int(meta["REDIR"]) == 1:
                        for f in range(F_own):
                            if ftgt_list[f] == best_dst:
                                continue
                            v = float(sel_logits[P + f])
                            if v > 0.0:
                                sel_fleets.append(f)
                            if v > best_sl:
                                best_sl = v
                                best_is_f = True
                                best_idx = f
                    if not sel_planets and not sel_fleets and best_idx >= 0:
                        if best_is_f:
                            sel_fleets.append(best_idx)
                        else:
                            sel_planets.append(best_idx)

                    best_pct = 50
                    if sel_planets and int(meta["NPCT"]) > 1:
                        npct = int(meta["NPCT"])
                        min_pct = npct
                        for i in sel_planets:
                            for k_i in range(npct):
                                if math.floor(pships_list[i] * (k_i + 1) / float(npct)) >= 1.0:
                                    if k_i < min_pct:
                                        min_pct = k_i
                                    break
                        if min_pct >= npct:
                            min_pct = 0
                        pm_bits = np.array([[[1.0 if i in sel_planets else 0.0 for i in range(P)]]], dtype=np.float32)
                        pm_t = torch.from_numpy(pm_bits)
                        pl = q_model.score_multiselect_pct(out["ms_feat"], tgt_t, pm_t)[0, 0].cpu().numpy()
                        best_k = min_pct + int(np.argmax(pl[min_pct:npct]))
                        best_pct = int(round((best_k + 1) * 100.0 / float(npct)))

                sel_p_lit = "[]int{" + ",".join(str(x) for x in sel_planets) + "}"
                sel_f_lit = "[]int{" + ",".join(str(x) for x in sel_fleets) + "}"
                fn_suffix = slot_suffix.strip()
                if fn_suffix == "_080W":
                    init_block = "\tUnloadModel(Model090)\n\tUnloadModel(Model0100)\n\tfor !InitModel(Model080W, 50000) {\n\t}\n\tUseModel(Model080W)"
                elif fn_suffix == "_0100":
                    init_block = "\tUnloadModel(Model090)\n\tUnloadModel(Model080W)\n\tfor !InitModel(Model0100, 50000) {\n\t}\n\tUseModel(Model0100)"
                else:
                    init_block = "\tUnloadModel(Model080W)\n\tUnloadModel(Model0100)\n\tfor !Init(50000) {\n\t}"
                cases_vex.append(f"""func testParity{fn_suffix}_{cname}() {{
{init_block}
	P := {P}
	Fown := {F_own}
	Fene := {F_ene}
	px := []float{{{",".join(_fmt_float(x) for x in px_list)}}}
	py := []float{{{",".join(_fmt_float(x) for x in py_list)}}}
	pr := []float{{{",".join(_fmt_float(x) for x in pr_list)}}}
	pMine := []float{{{",".join(_fmt_float(x) for x in pown_mine_f)}}}
	pShips := []float{{{",".join(_fmt_float(x) for x in pships_list)}}}
	pFeat := []float{{{",".join(_fmt_float(x) for x in pfeat_flat)}}}
	fx := []float{{{",".join(_fmt_float(x) for x in fx_list)}}}
	fy := []float{{{",".join(_fmt_float(x) for x in fy_list)}}}
	fvx := []float{{{",".join(_fmt_float(x) for x in fvx_list)}}}
	fvy := []float{{{",".join(_fmt_float(x) for x in fvy_list)}}}
	ftgt := []float{{{",".join(str(x) for x in ftgt_list)}}}
	fFeat := []float{{{",".join(_fmt_float(x) for x in ffeat_flat)}}}

	t0 := millis()
	r := Forward(P, Fown, Fene, px, py, pr, pMine, pShips, pFeat, fx, fy, fvx, fvy, ftgt, fFeat)
	dt := millis() - t0
	passDiff := abs(r.PassLogit - ({_fmt_float(pass_logit)}))
	bestDiff := abs(r.BestLogit - ({_fmt_float(best_val)}))
	valDiff := abs(r.Value - ({_fmt_float(val_expected)}))
	vOnly := ForwardValue(P, Fown, Fene, px, py, pr, pMine, pShips, pFeat, fx, fy, fvx, fvy, ftgt, fFeat)
	vOnlyDiff := abs(vOnly - r.Value)
	println("parity {cname}: kind=", r.Kind, "dst=", r.Dst, "pct=", r.Pct, "nP=", len(r.SrcPlanets), "nF=", len(r.SrcFleets), "passDiff=", passDiff, "bestDiff=", bestDiff, "valDiff=", valDiff, "ms=", dt)
	if passDiff > 0.002 {{
		panic("pass logit diff too large: " + str(passDiff))
	}}
	if bestDiff > 0.002 {{
		panic("best logit diff too large: " + str(bestDiff))
	}}
	if valDiff > 0.002 {{
		panic("value diff too large: " + str(valDiff))
	}}
	if vOnlyDiff > 0.0001 {{
		panic("ForwardValue mismatch: " + str(vOnlyDiff))
	}}
	if r.Kind != {best_kind} || r.Dst != {best_dst} {{
		panic("action mismatch: got (" + str(r.Kind) + "," + str(r.Dst) + ") want ({best_kind},{best_dst})")
	}}
	wantP := {sel_p_lit}
	wantF := {sel_f_lit}
	if len(r.SrcPlanets) != len(wantP) {{
		panic("selected planets len mismatch: got " + str(len(r.SrcPlanets)) + " want " + str(len(wantP)))
	}}
	for i := 0; i < len(wantP); i++ {{
		if r.SrcPlanets[i] != wantP[i] {{
			panic("selected planet mismatch at " + str(i))
		}}
	}}
	if len(r.SrcFleets) != len(wantF) {{
		panic("selected fleets len mismatch: got " + str(len(r.SrcFleets)) + " want " + str(len(wantF)))
	}}
	for i := 0; i < len(wantF); i++ {{
		if r.SrcFleets[i] != wantF[i] {{
			panic("selected fleet mismatch at " + str(i))
		}}
	}}
	if len(wantP) > 0 && r.Pct != {best_pct} {{
		panic("pct mismatch: got " + str(r.Pct) + " want {best_pct}")
	}}
}}""")
            else:
                send_mat = logits[1 : 1 + max_p * max_p].reshape(max_p, max_p)[:P, :P]
                redir_mat = logits[1 + max_p * max_p :].reshape(max_f, max_p)[:F_own, :P]

                cands = [(pass_logit, 0, -1, -1)]
                for i in range(P):
                    if pown_list[i] != 1 or pships_list[i] < 1.0:
                        continue
                    for j in range(P):
                        if i == j:
                            continue
                        cands.append((float(send_mat[i, j]), 1, i, j))
                for f in range(F_own):
                    for j in range(P):
                        if ftgt_list[f] == j:
                            continue
                        cands.append((float(redir_mat[f, j]), 2, f, j))
                cands.sort(key=lambda t: t[0], reverse=True)
                best_val, best_kind, best_src, best_dst = cands[0]

                best_pct = 50
                if best_kind == 1 and "pct_feat" in out:
                    src_t = torch.tensor([[best_src]], dtype=torch.long)
                    dst_t = torch.tensor([[best_dst]], dtype=torch.long)
                    pl = q_model.score_pct(out["pct_feat"], src_t, dst_t)[0, 0].cpu().numpy()
                    best_k = int(np.argmax(pl))
                    best_pct = (best_k + 1) * 5

                cases_vex.append(f"""func testParity_{cname}() {{
	for !Init(50000) {{
	}}
	P := {P}
	Fown := {F_own}
	Fene := {F_ene}
	px := []float{{{",".join(_fmt_float(x) for x in px_list)}}}
	py := []float{{{",".join(_fmt_float(x) for x in py_list)}}}
	pr := []float{{{",".join(_fmt_float(x) for x in pr_list)}}}
	pMine := []float{{{",".join(_fmt_float(x) for x in pown_mine_f)}}}
	pShips := []float{{{",".join(_fmt_float(x) for x in pships_list)}}}
	pFeat := []float{{{",".join(_fmt_float(x) for x in pfeat_flat)}}}
	fx := []float{{{",".join(_fmt_float(x) for x in fx_list)}}}
	fy := []float{{{",".join(_fmt_float(x) for x in fy_list)}}}
	fvx := []float{{{",".join(_fmt_float(x) for x in fvx_list)}}}
	fvy := []float{{{",".join(_fmt_float(x) for x in fvy_list)}}}
	ftgt := []float{{{",".join(str(x) for x in ftgt_list)}}}
	fFeat := []float{{{",".join(_fmt_float(x) for x in ffeat_flat)}}}

	t0 := millis()
	r := Forward(P, Fown, Fene, px, py, pr, pMine, pShips, pFeat, fx, fy, fvx, fvy, ftgt, fFeat)
	dt := millis() - t0
	passDiff := abs(r.PassLogit - ({_fmt_float(pass_logit)}))
	bestDiff := abs(r.BestLogit - ({_fmt_float(best_val)}))
	valDiff := abs(r.Value - ({_fmt_float(val_expected)}))
	println("parity {cname}: kind=", r.Kind, "src=", r.Src, "dst=", r.Dst, "pct=", r.Pct, "passDiff=", passDiff, "bestDiff=", bestDiff, "valDiff=", valDiff, "ms=", dt)
	if passDiff > 0.002 {{
		panic("pass logit diff too large: " + str(passDiff))
	}}
	if bestDiff > 0.002 {{
		panic("best logit diff too large: " + str(bestDiff))
	}}
	if valDiff > 0.002 {{
		panic("value diff too large: " + str(valDiff))
	}}
	if r.Kind != {best_kind} || r.Src != {best_src} || r.Dst != {best_dst} {{
		panic("action mismatch: got (" + str(r.Kind) + "," + str(r.Src) + "," + str(r.Dst) + ") want ({best_kind},{best_src},{best_dst})")
	}}
	if r.Kind == 1 && r.Pct != {best_pct} {{
		panic("pct mismatch: got " + str(r.Pct) + " want {best_pct}")
	}}
}}""")

    test_src = "package mznet\n\n// Auto-generated PyTorch->VEX exact parity tests.\n\n" + "\n\n".join(cases_vex) + "\n"
    test_path.write_text(test_src, encoding="utf-8")


def _resolve_version_entry(version: str, out_dir: Path) -> Tuple[Optional[str], Optional[Path]]:
    """Look up a GalconZero semver ID (e.g. '0.5.3' or 'v0.5.3') in g3_mod/galconzero_versions.json."""
    norm_ver = version.lstrip("vV")
    candidates = [
        out_dir.parent / "galconzero_versions.json",
        Path(__file__).resolve().parents[2] / "g3_mod" / "galconzero_versions.json",
    ]
    for reg_path in candidates:
        if reg_path.is_file():
            data = json.loads(reg_path.read_text(encoding="utf-8"))
            versions = data.get("versions", {})
            entry = versions.get(norm_ver) or versions.get(version)
            if isinstance(entry, dict):
                label = str(entry.get("display_name") or f"GalconZero v{norm_ver}")
                run_dir = entry.get("run_dir")
                ckpt = entry.get("checkpoint")
                model_path: Optional[Path] = None
                weights_file = entry.get("weights_file")
                if weights_file:
                    cand = Path(__file__).resolve().parents[1] / "bots" / "galconzero" / "weights" / str(weights_file)
                    if cand.is_file():
                        return label, cand
                if run_dir and ckpt:
                    for root in (Path("/home/evan/minizero_runs"), Path(r"\\wsl.localhost\Ubuntu\home\evan\minizero_runs")):
                        for sub in ("model", "final_checkpoints"):
                            cand = root / str(run_dir) / sub / str(ckpt)
                            if cand.is_file():
                                model_path = cand
                                break
                        if model_path is not None:
                            break
                return label, model_path
    return f"GalconZero v{norm_ver}", None


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Export GalconZero Entity Transformer (.pt) to pure VEX.")
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="Path to TorchScript .pt checkpoint (auto-resolved if --version is in galconzero_versions.json)",
    )
    parser.add_argument("--out", type=Path, default=Path("g3_mod/mznet"), help="Output VEX package directory")
    parser.add_argument("--version", default=None, help="GalconZero version ID (e.g. 'v0.9') from galconzero_versions.json")
    parser.add_argument("--label", default=None, help="Display MODEL_LABEL (defaults to 'GalconZero <version>')")
    parser.add_argument("--parity", action="store_true", help="Also generate mznet_test.vex with PyTorch golden fixtures")
    parser.add_argument("--slot-suffix", default="", help="Optional secondary model suffix (e.g. '_080W') for multi-model mznet")
    parser.add_argument("--out-file", default=None, help="Optional explicit output filename inside --out")
    parser.add_argument("--feature-version", type=int, default=None, help="Override FEAT_VER (auto-detected from .pt get_feature_version() when present)")
    args = parser.parse_args(argv)

    model_path = args.model
    model_label = args.label
    if args.version:
        reg_label, reg_model = _resolve_version_entry(args.version, args.out)
        if model_label is None:
            model_label = reg_label
        if model_path is None:
            model_path = reg_model
    if model_path is None:
        parser.error("--model is required unless --version resolves to an existing checkpoint in galconzero_versions.json")
    if model_label is None:
        model_label = "GalconZero"

    out_path = export_model_to_vex(
        model_path,
        args.out,
        write_parity_test=args.parity,
        model_label=model_label,
        slot_suffix=args.slot_suffix,
        out_filename=args.out_file,
        feature_version=args.feature_version,
    )
    size_kb = out_path.stat().st_size / 1024.0
    print(f"Exported {model_path} ({model_label}) -> {out_path} ({size_kb:.1f} KiB)")
    if args.parity:
        sfx = args.slot_suffix.strip()
        test_name = f"mznet{sfx.lower()}_test.vex" if sfx else "mznet_test.vex"
        print(f"Wrote parity test suite -> {args.out / test_name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
