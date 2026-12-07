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


def _pack_u8_to_floats(u8: np.ndarray) -> List[int]:
    """Pack 3 uint8 bytes per IEEE754 float32 exact integer: b0 + 256*b1 + 65536*b2."""
    n = int(u8.size)
    rem = n % 3
    if rem:
        pad = np.zeros(3 - rem, dtype=np.uint8)
        u8 = np.concatenate([u8, pad])
    tri = u8.reshape(-1, 3).astype(np.int64)
    packed = tri[:, 0] + tri[:, 1] * 256 + tri[:, 2] * 65536
    return packed.tolist()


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
    policy_ch = int(sd["p_policy_proj.weight"].shape[0])
    embed_dim = int(sd["send_src_proj.weight"].shape[0])
    pass_hidden = int(sd["pass_fc1.weight"].shape[0])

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

    has_pct_head = "pct_head.out_fc.weight" in sd
    num_send_pcts = int(sd["pct_head.out_fc.weight"].shape[0]) if has_pct_head else 1
    pct_hidden = int(sd["pct_head.src_fc.weight"].shape[0]) if has_pct_head else 0
    has_redirect = "redir_src_proj.weight" in sd

    meta = {
        "D": d_model,
        "HEADS": num_heads,
        "LAYERS": num_layers,
        "FFN": ffn_dim,
        "EH": edge_hidden,
        "PF": planet_feat_dim,
        "FF": fleet_feat_dim,
        "PCH": policy_ch,
        "EMB": embed_dim,
        "PASSH": pass_hidden,
        "NPCT": num_send_pcts,
        "PCTH": pct_hidden,
        "REDIR": 1 if has_redirect else 0,
        "BUCKETS": (planet_feat_dim - 13) // 2,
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
    add_ln("p_policy_norm")
    add_ln("f_policy_norm")
    add_ln("pass_norm")

    return meta, linears, lns, slopes


def export_model_to_vex(
    model_path: Path,
    out_dir: Path,
    *,
    write_parity_test: bool = False,
    model_label: str = "exp_6p_entity_tf_64d_redir_pct5",
) -> Path:
    m = torch.jit.load(str(model_path), map_location="cpu")
    m.eval()
    sd = m.state_dict()
    meta, linears, lns, slopes = _extract_layers(sd)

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
    packed_wp = _pack_u8_to_floats(flat_u8)
    flat_sc = np.concatenate(all_sc).tolist()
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
    mzw_path = out_dir / "mzw.vex"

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
        f"const PCH = {meta['PCH']}",
        f"const EMB = {meta['EMB']}",
        f"const PASSH = {meta['PASSH']}",
        f"const NPCT = {meta['NPCT']}",
        f"const PCTH = {meta['PCTH']}",
        f"const REDIR = {meta['REDIR']}",
        f"const BUCKETS = {meta['BUCKETS']}",
        f"const GSIZE = {GROUP_SIZE}",
        f"const WTOTAL = {w_off}",
        "",
        "var WLT = []float{" + ",".join(str(x) for x in wlt) + "}",
        "var WSO = []float{" + ",".join(str(x) for x in wso) + "}",
        "var WSC = []float{" + ",".join(_fmt_float(x) for x in flat_sc) + "}",
        "var WP = []float{" + ",".join(str(x) for x in packed_wp) + "}",
        "var WB = []float{" + ",".join(_fmt_float(x) for x in flat_b) + "}",
        "var LNT = []float{" + ",".join(str(x) for x in ln_tab) + "}",
        "var WLN = []float{" + ",".join(_fmt_float(x) for x in flat_ln) + "}",
        "var WSLOPE = []float{" + ",".join(_fmt_float(x) for x in slopes) + "}",
        "",
    ]
    mzw_path.write_text("\n".join(lines), encoding="utf-8")

    if write_parity_test:
        _write_parity_test(m, meta, out_dir / "mznet_test.vex")

    return mzw_path


def _write_parity_test(model: torch.jit.ScriptModule, meta: Dict[str, int], test_path: Path) -> None:
    """Generate deterministic PyTorch golden fixtures and a vexigo test verifying exact VEX parity."""
    # Build a dequantized clone matching the exact int8 group-quantized weights stored in mzw.vex
    def _dq_mat(w_oi: np.ndarray) -> np.ndarray:
        w_io = np.ascontiguousarray(w_oi.T, dtype=np.float32)
        q_u8, sc = _quantize_groups(w_io.reshape(-1), GROUP_SIZE)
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
        ("opening_6p_no_fleets", 6, 0, 0),
        ("midgame_6p_fleets", 6, 3, 2),
        ("midgame_12p_fleets", 12, 4, 3),
    ]

    with torch.no_grad():
        for idx, (cname, P, F_own, F_ene) in enumerate(specs):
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
            pass_logit = float(logits[0])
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

            pown_mine_f = [1.0 if o == 1 else 0.0 for o in pown_list]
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
	println("parity {cname}: kind=", r.Kind, "src=", r.Src, "dst=", r.Dst, "pct=", r.Pct, "passDiff=", passDiff, "bestDiff=", bestDiff, "ms=", dt)
	if passDiff > 0.002 {{
		panic("pass logit diff too large: " + str(passDiff))
	}}
	if bestDiff > 0.002 {{
		panic("best logit diff too large: " + str(bestDiff))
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


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Export MiniZero Entity Transformer (.pt) to pure VEX.")
    parser.add_argument(
        "--model",
        type=Path,
        default=Path(
            r"\\wsl.localhost\Ubuntu\home\evan\minizero_runs\exp_6p_entity_tf_64d_redir_pct5\model\weight_iter_450000.pt"
        ),
        help="Path to TorchScript .pt checkpoint",
    )
    parser.add_argument("--out", type=Path, default=Path("g3_mod/mznet"), help="Output VEX package directory")
    parser.add_argument("--label", default="exp_6p_entity_tf_64d_redir_pct5@450k", help="Model label comment")
    parser.add_argument("--parity", action="store_true", help="Also generate mznet_test.vex with PyTorch golden fixtures")
    args = parser.parse_args(argv)

    out_path = export_model_to_vex(args.model, args.out, write_parity_test=args.parity, model_label=args.label)
    size_kb = out_path.stat().st_size / 1024.0
    print(f"Exported {args.model} -> {out_path} ({size_kb:.1f} KiB)")
    if args.parity:
        print(f"Wrote parity test suite -> {args.out / 'mznet_test.vex'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
