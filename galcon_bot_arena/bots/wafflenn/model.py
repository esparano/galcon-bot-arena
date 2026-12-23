"""Pure-NumPy inference engine for Waffle's Galcon neural network (``reach6`` + opening net ``opl1``).

Exact port of ``galcon_nn_mod/nn/nn.vex``:
- 2-layer pre-norm Transformer (``D=96``, ``HEADS=4``, ``dh=24``) with learned pairwise distance
  attention slopes (``WSLOPE``) and bidirectional fleet-to-target attention biases (``WREL``).
- Three policy heads: target planet (+ hold via ``MarginHold``), target-conditioned source
  selection over planets and fleets, and 20-bucket send percentage (5%..100%).
- Two networks of identical architecture: main net (index 0, ``reach6``) and opening net
  (index 1, ``opl1``) used for the first ``SWAPT = 10.0`` seconds of match time.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

DEFAULT_WEIGHTS_PATH = Path(__file__).with_name("weights.npz")
IM5_CTL_WEIGHTS_PATH = Path(__file__).with_name("weights_im5_ctl.npz")
IM7_CTL_WEIGHTS_PATH = Path(__file__).with_name("weights_im7_ctl.npz")
AV1_S5_WEIGHTS_PATH = Path(__file__).with_name("weights_av1_s5.npz")
EXPAND1_WEIGHTS_PATH = Path(__file__).with_name("weights_expand1.npz")
CE1B_WEIGHTS_PATH = Path(__file__).with_name("weights_ce1b.npz")
CMB4_WEIGHTS_PATH = Path(__file__).with_name("weights_cmb4.npz")
CF1_A_WEIGHTS_PATH = Path(__file__).with_name("weights_cf1_a.npz")
CF2_B_WEIGHTS_PATH = Path(__file__).with_name("weights_cf2_b.npz")
NORE1B_WEIGHTS_PATH = Path(__file__).with_name("weights_nore1b.npz")
TUN2_WEIGHTS_PATH = Path(__file__).with_name("weights_tun2.npz")
NS1_WEIGHTS_PATH = Path(__file__).with_name("weights_ns1.npz")
WAFFLENN_MAIN_VERSION = "reach6"
WAFFLENN_OPENING_VERSION = "opl1"
WAFFLENN_MOD_BUILD = "v0.0.51"
WAFFLENN_VERSION = f"{WAFFLENN_MAIN_VERSION}+{WAFFLENN_OPENING_VERSION} (mod {WAFFLENN_MOD_BUILD})"
WAFFLENN_MAIN_ONLY_VERSION = f"{WAFFLENN_MAIN_VERSION} (mod {WAFFLENN_MOD_BUILD})"
WAFFLENN_IM5_MODEL_VERSION = "im5_ctl"
WAFFLENN_IM5_MOD_BUILD = "v0.0.53"
WAFFLENN_IM5_VERSION = f"{WAFFLENN_IM5_MODEL_VERSION} (mod {WAFFLENN_IM5_MOD_BUILD})"
WAFFLENN_IM7_MODEL_VERSION = "im7_ctl"
WAFFLENN_IM7_MOD_BUILD = "v0.0.53-126"
WAFFLENN_IM7_VERSION = f"{WAFFLENN_IM7_MODEL_VERSION} (mod {WAFFLENN_IM7_MOD_BUILD})"
WAFFLENN_AV1_S5_MODEL_VERSION = "av1_s5"
WAFFLENN_AV1_S5_MOD_BUILD = "v0.0.53-126"
WAFFLENN_AV1_S5_VERSION = f"{WAFFLENN_AV1_S5_MODEL_VERSION} (mod {WAFFLENN_AV1_S5_MOD_BUILD})"
WAFFLENN_EXPAND1_VERSION = f"expand1 (mod {WAFFLENN_AV1_S5_MOD_BUILD})"
WAFFLENN_CE1B_MODEL_VERSION = "ce1b"
WAFFLENN_CE1B_MOD_BUILD = "v0.0.54"
WAFFLENN_CE1B_VERSION = f"{WAFFLENN_CE1B_MODEL_VERSION} (mod {WAFFLENN_CE1B_MOD_BUILD})"
WAFFLENN_CMB4_MODEL_VERSION = "cmb4"
WAFFLENN_CMB4_MOD_BUILD = "v0.0.57"
WAFFLENN_CMB4_VERSION = f"{WAFFLENN_CMB4_MODEL_VERSION} (mod {WAFFLENN_CMB4_MOD_BUILD})"
WAFFLENN_CF1_A_VERSION = f"cf1_a (mod {WAFFLENN_CMB4_MOD_BUILD})"
WAFFLENN_CF2_B_VERSION = f"cf2_b (mod {WAFFLENN_CMB4_MOD_BUILD})"
WAFFLENN_NORE1B_VERSION = f"nore1b (mod {WAFFLENN_CE1B_MOD_BUILD})"
WAFFLENN_TUN2_VERSION = f"tun2 (mod {WAFFLENN_IM7_MOD_BUILD})"
WAFFLENN_NS1_VERSION = f"ns1 (mod {WAFFLENN_IM7_MOD_BUILD})"
_INV_SQRT2 = np.float32(0.7071067811865475)


def _erf_f32(x: np.ndarray) -> np.ndarray:
    """Fast vectorized ``erf`` accurate to float32 machine precision (Abramowitz & Stegun 7.1.26)."""
    ax = np.abs(x)
    t = np.float32(1.0) / (np.float32(1.0) + np.float32(0.3275911) * ax)
    poly = t * (
        np.float32(0.254829592)
        + t
        * (
            np.float32(-0.284496736)
            + t
            * (
                np.float32(1.421413741)
                + t * (np.float32(-1.453152027) + t * np.float32(1.061405429))
            )
        )
    )
    y = np.float32(1.0) - poly * np.exp(-ax * ax)
    return np.copysign(y, x)


def _gelu(x: np.ndarray) -> np.ndarray:
    return np.float32(0.5) * x * (np.float32(1.0) + _erf_f32(x * _INV_SQRT2))


def _layernorm(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    xc = x - mean
    var = (xc * xc).mean(axis=-1, keepdims=True)
    return xc * (gamma / np.sqrt(var + np.float32(1e-5))) + beta


@dataclass(frozen=True)
class ForwardResult:
    """Output of one ``WaffleNNModel`` forward pass."""

    target_slot: int  # 0..P-1, or -1 for hold
    percent: int  # 5..100 in steps of 5 (100 on hold)
    selected: np.ndarray  # bool array of length P + F
    target_logits: np.ndarray  # float32 array of length P + 1 (P planets, then hold)


@dataclass(frozen=True)
class _NetWeights:
    """Unpacked float32 weights for one network (main or opening)."""

    w_tok0: np.ndarray  # (nIn0, D)
    b_tok0: np.ndarray  # (D,)
    w_tok1: np.ndarray  # (D, D)
    b_tok1: np.ndarray  # (D,)
    w_glob0: np.ndarray  # (nIn2, D)
    b_glob0: np.ndarray  # (D,)
    w_glob1: np.ndarray  # (D, D)
    b_glob1: np.ndarray  # (D,)
    # Per transformer layer: (w_qkv_scaled, b_qkv_scaled, w_out, b_out, w_mlp0, b_mlp0, w_mlp1, b_mlp1)
    layers: Tuple[Tuple[np.ndarray, ...], ...]
    # LayerNorms: 2*LAYERS + 1 pairs of (gamma, beta)
    ln_gamma: Tuple[np.ndarray, ...]
    ln_beta: Tuple[np.ndarray, ...]
    w_slope: np.ndarray  # (HEADS,)
    w_rel_ft: np.ndarray  # (HEADS,) fleet -> target
    w_rel_tf: np.ndarray  # (HEADS,) target -> fleet
    # Heads
    w_tgt0: np.ndarray
    b_tgt0: np.ndarray
    w_tgt1: np.ndarray
    b_tgt1: np.ndarray
    w_hold0: np.ndarray
    b_hold0: np.ndarray
    w_hold1: np.ndarray
    b_hold1: np.ndarray
    w_pct0: np.ndarray
    b_pct0: np.ndarray
    w_pct1: np.ndarray
    b_pct1: np.ndarray
    w_sel_own: np.ndarray  # (D, D)
    w_sel_tgt: np.ndarray  # (D, D)
    w_sel_prod: np.ndarray  # (D, D)
    w_sel_ex: np.ndarray  # (4, D)
    b_sel0: np.ndarray  # (D,)
    w_sel1: np.ndarray  # (D, 4)
    b_sel1: np.ndarray  # (4,)


def _unpack_one_net(
    d_model: int,
    heads: int,
    n_layers: int,
    wlt: np.ndarray,
    wso: np.ndarray,
    q_flat: np.ndarray,
    wsc: np.ndarray,
    wb: np.ndarray,
    wln: np.ndarray,
    wslope: np.ndarray,
    wrel: np.ndarray,
) -> _NetWeights:
    """Vectorized lossless unpack matching ``nn.vex:Init`` and ``arrange`` bit-for-bit."""
    n_linear = len(wlt) // 4
    weights: List[np.ndarray] = []
    biases: List[np.ndarray] = []

    for k in range(n_linear):
        nin4 = int(wlt[k * 4])
        nout4 = int(wlt[k * 4 + 1])
        qo = int(wlt[k * 4 + 2])
        bo = int(wlt[k * 4 + 3])
        nin = 4 * nin4
        nout = 4 * nout4
        so = int(wso[k])
        n_blocks = nin4 * nout4

        q_blk = q_flat[qo : qo + nin * nout].reshape(nout4, nin4, 4, 4).astype(np.float32)
        sc_blk = wsc[so : so + n_blocks].reshape(nout4, nin4, 1, 1).astype(np.float32)
        # VEX Init: blk = ob*nin4 + ib; e = ei*4 + eo -> row = 4*ib + ei, col = 4*ob + eo
        w_k = ((q_blk - np.float32(128.0)) * sc_blk).transpose(1, 2, 0, 3).reshape(nin, nout)
        weights.append(np.ascontiguousarray(w_k, dtype=np.float32))
        biases.append(np.ascontiguousarray(wb[bo : bo + nout], dtype=np.float32))

    dh = d_model // heads
    q_scale = np.float32(1.0 / math.sqrt(float(dh)))
    layer_tuples: List[Tuple[np.ndarray, ...]] = []
    for l_idx in range(n_layers):
        kq = 4 + l_idx * 4
        w_qkv = weights[kq].copy()
        b_qkv = biases[kq].copy()
        # Fold 1/sqrt(dh) into Q weights and biases (identical to nn.vex:arrange)
        w_qkv[:, :d_model] *= q_scale
        b_qkv[:d_model] *= q_scale
        layer_tuples.append(
            (
                np.ascontiguousarray(w_qkv),
                np.ascontiguousarray(b_qkv),
                weights[kq + 1],
                biases[kq + 1],
                weights[kq + 2],
                biases[kq + 2],
                weights[kq + 3],
                biases[kq + 3],
            )
        )

    n_ln = 2 * n_layers + 1
    ln_gamma: List[np.ndarray] = []
    ln_beta: List[np.ndarray] = []
    for l_idx in range(n_ln):
        o = l_idx * 2 * d_model
        ln_gamma.append(np.ascontiguousarray(wln[o : o + d_model], dtype=np.float32))
        ln_beta.append(np.ascontiguousarray(wln[o + d_model : o + 2 * d_model], dtype=np.float32))

    kh = 4 + n_layers * 4
    ks = kh + 6
    w_sel = weights[ks]
    return _NetWeights(
        w_tok0=weights[0],
        b_tok0=biases[0],
        w_tok1=weights[1],
        b_tok1=biases[1],
        w_glob0=weights[2],
        b_glob0=biases[2],
        w_glob1=weights[3],
        b_glob1=biases[3],
        layers=tuple(layer_tuples),
        ln_gamma=tuple(ln_gamma),
        ln_beta=tuple(ln_beta),
        w_slope=np.ascontiguousarray(wslope[:heads], dtype=np.float32),
        w_rel_ft=np.ascontiguousarray(wrel[:heads], dtype=np.float32),
        w_rel_tf=np.ascontiguousarray(wrel[heads : 2 * heads], dtype=np.float32),
        w_tgt0=weights[kh],
        b_tgt0=biases[kh],
        w_tgt1=weights[kh + 1],
        b_tgt1=biases[kh + 1],
        w_hold0=weights[kh + 2],
        b_hold0=biases[kh + 2],
        w_hold1=weights[kh + 3],
        b_hold1=biases[kh + 3],
        w_pct0=weights[kh + 4],
        b_pct0=biases[kh + 4],
        w_pct1=weights[kh + 5],
        b_pct1=biases[kh + 5],
        w_sel_own=np.ascontiguousarray(w_sel[0:d_model]),
        w_sel_tgt=np.ascontiguousarray(w_sel[d_model : 2 * d_model]),
        w_sel_prod=np.ascontiguousarray(w_sel[2 * d_model : 3 * d_model]),
        w_sel_ex=np.ascontiguousarray(w_sel[3 * d_model : 3 * d_model + 4]),
        b_sel0=biases[ks],
        w_sel1=weights[ks + 1],
        b_sel1=biases[ks + 1],
    )


class WaffleNNModel:
    """Loaded Waffle Galcon neural network(s) with exact float32 NumPy forward pass."""

    def __init__(self, weights_path: str | Path = DEFAULT_WEIGHTS_PATH) -> None:
        self.weights_path = Path(weights_path)
        with np.load(self.weights_path) as data:
            self.d_model = int(data["D"])
            self.heads = int(data["HEADS"])
            self.dh = self.d_model // self.heads
            self.n_layers = int(data["LAYERS"])
            self.tf = int(data["TF"])
            self.gf = int(data["GF"]) if "GF" in data else (21 if self.tf >= 73 else 10)
            self.g3r = int(data["G3R"])
            self.num_nets = int(data["NETS"])
            self.swap_t = float(data["SWAPT"])
            wlt = data["WLT"]
            wso = data["WSO"]
            nets: List[_NetWeights] = []
            for idx in range(self.num_nets):
                nets.append(
                    _unpack_one_net(
                        self.d_model,
                        self.heads,
                        self.n_layers,
                        wlt,
                        wso,
                        data[f"q{idx}"],
                        data[f"wsc{idx}"],
                        data[f"wb{idx}"],
                        data[f"wln{idx}"],
                        data[f"wslope{idx}"],
                        data[f"wrel{idx}"],
                    )
                )
            self.nets: Tuple[_NetWeights, ...] = tuple(nets)

    def net_index_for(self, match_time: float, *, use_opening_net: bool = True, swap_t: Optional[float] = None) -> int:
        threshold = self.swap_t if swap_t is None else float(swap_t)
        if use_opening_net and self.num_nets > 1 and match_time < threshold:
            return 1
        return 0

    @staticmethod
    def margin_target(target_logits: np.ndarray, n_planets: int) -> int:
        """Apply ``nn.vex:MarginTarget``: hold only if hold probability >= 0.5, else argmax planet."""
        if n_planets <= 0:
            return -1
        pl_logits = target_logits[:n_planets]
        hold_logit = float(target_logits[n_planets])
        best = int(np.argmax(pl_logits))
        diffs = pl_logits.astype(np.float64) - hold_logit
        if float(diffs[best]) > 50.0:
            return best
        z = float(np.sum(np.exp(diffs)))
        if z <= 1.0:
            return -1
        return best

    @staticmethod
    def tun_legal(n_planets: int, tok: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Compute tunnel-only legality matrices ``(leg[P, P], legt[P])`` matching ``nn.vex:TunLegal``."""
        p_cnt = int(n_planets)
        leg = np.zeros((p_cnt, p_cnt), dtype=bool)
        legt = np.zeros(p_cnt, dtype=bool)
        if p_cnt <= 1:
            return leg, legt
        tx = tok[:p_cnt, 5].astype(np.float64) * 480.0
        ty = tok[:p_cnt, 6].astype(np.float64) * 320.0
        own_idx = np.flatnonzero(tok[:p_cnt, 2] > 0.5)
        if len(own_idx) == 0:
            return leg, legt
        # Distances from own planets to all planets: shape (no, P)
        dx = tx[own_idx, None] - tx[None, :]
        dy = ty[own_idx, None] - ty[None, :]
        d_own = np.sqrt(dx * dx + dy * dy)
        twice_rad = 60.0 * tok[:p_cnt, 10].astype(np.float64)
        for a, s in enumerate(own_idx):
            if float(tok[s, 8]) * 100.0 < 1.0:
                continue
            for t in range(p_cnt):
                if t == s:
                    continue
                ft = float(d_own[a, t])
                ok = True
                for b, p in enumerate(own_idx):
                    if p == s or p == t:
                        continue
                    fp = float(d_own[a, p])
                    if fp >= ft:
                        continue
                    pt = float(d_own[b, t])
                    if pt < ft and (fp + pt - float(twice_rad[p])) < ft:
                        ok = False
                        break
                if ok:
                    leg[s, t] = True
                    legt[t] = True
        return leg, legt

    def forward(
        self,
        n_planets: int,
        n_fleets: int,
        tok: np.ndarray,
        ftgt: np.ndarray,
        selok: np.ndarray,
        glob: np.ndarray,
        *,
        net_index: int = 0,
        margin_hold: bool = True,
        limited: bool = False,
        locked: bool = False,
        no_own: bool = False,
        one_source: bool = False,
    ) -> ForwardResult:
        """Run one complete forward pass matching ``nn.vex:Forward``."""
        net = self.nets[net_index if 0 <= net_index < self.num_nets else 0]
        p_cnt = int(n_planets)
        f_cnt = int(n_fleets)
        tn = p_cnt + f_cnt
        t_tot = 1 + tn
        d_model = self.d_model
        heads = self.heads
        dh = self.dh

        # Pairwise distances in token space (global token row/col stay 0)
        x = np.zeros(t_tot, dtype=np.float32)
        y = np.zeros(t_tot, dtype=np.float32)
        if tn > 0:
            x[1:] = tok[:, 5] * np.float32(480.0)
            y[1:] = tok[:, 6] * np.float32(320.0)
        dx = x[:, None] - x[None, :]
        dy = y[:, None] - y[None, :]
        dist = np.sqrt(dx * dx + dy * dy) * np.float32(1.0 / 480.0)
        dist[0, :] = np.float32(0.0)
        dist[:, 0] = np.float32(0.0)

        # Token & global embeddings into h (T, D)
        h = np.empty((t_tot, d_model), dtype=np.float32)
        nin0 = net.w_tok0.shape[0]
        if tok.shape[1] != nin0:
            x0 = np.zeros((tn, nin0), dtype=np.float32)
            x0[:, : tok.shape[1]] = tok
        else:
            x0 = tok
        e1 = _gelu(x0 @ net.w_tok0 + net.b_tok0)
        h[1:] = e1 @ net.w_tok1 + net.b_tok1

        nin2 = net.w_glob0.shape[0]
        g0 = np.zeros((1, nin2), dtype=np.float32)
        g0[0, : len(glob)] = glob
        g1 = _gelu(g0 @ net.w_glob0 + net.b_glob0)
        h[0] = (g1 @ net.w_glob1 + net.b_glob1)[0]

        # Precompute fleet -> target edge indices once for all layers
        if f_cnt > 0:
            f_targets = ftgt[p_cnt:]
            valid_f = np.flatnonzero(f_targets >= 0)
            fq_idx = 1 + p_cnt + valid_f
            tq_idx = 1 + f_targets[valid_f].astype(np.intp)
        else:
            fq_idx = None
            tq_idx = None

        # Precompute distance attention bias (HEADS, T, T) once for all layers
        dist_bias = dist[None, :, :] * net.w_slope[:, None, None]
        if fq_idx is not None and len(fq_idx) > 0:
            dist_bias[:, fq_idx, tq_idx] += net.w_rel_ft[:, None]
            dist_bias[:, tq_idx, fq_idx] += net.w_rel_tf[:, None]

        # Transformer layers
        for l_idx, (w_qkv, b_qkv, w_out, b_out, w_mlp0, b_mlp0, w_mlp1, b_mlp1) in enumerate(net.layers):
            hn = _layernorm(h, net.ln_gamma[2 * l_idx], net.ln_beta[2 * l_idx])
            qkv = (hn @ w_qkv + b_qkv).reshape(t_tot, 3, heads, dh)
            q = qkv[:, 0].transpose(1, 0, 2)  # (HEADS, T, dh)
            k = qkv[:, 1].transpose(1, 2, 0)  # (HEADS, dh, T)
            v = qkv[:, 2].transpose(1, 0, 2)  # (HEADS, T, dh)

            scores = np.matmul(q, k) + dist_bias  # (HEADS, T, T)
            scores -= scores.max(axis=-1, keepdims=True)
            probs = np.exp(scores)
            probs /= probs.sum(axis=-1, keepdims=True)

            av = np.matmul(probs, v).transpose(1, 0, 2).reshape(t_tot, d_model)
            h = h + (av @ w_out + b_out)

            hn = _layernorm(h, net.ln_gamma[2 * l_idx + 1], net.ln_beta[2 * l_idx + 1])
            mlp = _gelu(hn @ w_mlp0 + b_mlp0)
            h = h + (mlp @ w_mlp1 + b_mlp1)

        # Final layernorm
        hn = _layernorm(h, net.ln_gamma[2 * self.n_layers], net.ln_beta[2 * self.n_layers])

        # Target & hold heads
        th = _gelu(hn[1 : 1 + p_cnt] @ net.w_tgt0 + net.b_tgt0)
        to = th @ net.w_tgt1 + net.b_tgt1  # (P, 4)
        hh = _gelu(hn[0:1] @ net.w_hold0 + net.b_hold0)
        ho = hh @ net.w_hold1 + net.b_hold1  # (1, 4)

        tl = np.empty(p_cnt + 1, dtype=np.float32)
        if limited:
            leg, legt = self.tun_legal(p_cnt, tok)
            tl[:p_cnt] = np.where(legt, to[:, 0], np.float32(-1e9))
        else:
            leg = None
            tl[:p_cnt] = to[:, 0]
            if locked and len(glob) > 18 and float(glob[18]) > 0.5:
                enemy_mask = tok[:p_cnt, 3] > np.float32(0.5)
                tl[:p_cnt] = np.where(enemy_mask, np.float32(-1e9), tl[:p_cnt])
            if no_own:
                own_mask = tok[:p_cnt, 2] > np.float32(0.5)
                tl[:p_cnt] = np.where(own_mask, np.float32(-1e9), tl[:p_cnt])
        tl[p_cnt] = ho[0, 0]

        if margin_hold:
            best = self.margin_target(tl, p_cnt)
        else:
            best_p = int(np.argmax(tl[:p_cnt])) if p_cnt > 0 else -1
            best = best_p if (best_p >= 0 and float(tl[best_p]) > float(tl[p_cnt])) else -1

        sel = np.zeros(tn, dtype=bool)
        if best < 0:
            return ForwardResult(target_slot=-1, percent=100, selected=sel, target_logits=tl)

        # Selection head conditioned on chosen target
        ti = 1 + best
        ht = hn[ti]  # (D,)
        tb = ht @ net.w_sel_tgt + net.b_sel0  # (D,)

        if limited:
            assert leg is not None
            cand = np.flatnonzero((selok[:p_cnt] != 0) & leg[:, best])
            if len(cand) == 0:
                return ForwardResult(target_slot=-1, percent=100, selected=sel, target_logits=tl)
            hc = hn[1 + cand]  # (nc, D)
            pr = hc * ht[None, :]
            ex = np.zeros((len(cand), 4), dtype=np.float32)
            ex[:, 0] = dist[1 + cand, ti]
            sh = _gelu(tb[None, :] + hc @ net.w_sel_own + pr @ net.w_sel_prod + ex @ net.w_sel_ex)
            so = sh @ net.w_sel1 + net.b_sel1  # (nc, 4)
            bc = int(np.argmax(so[:, 0]))
            if float(so[bc, 0]) < 0.0:
                return ForwardResult(target_slot=-1, percent=100, selected=sel, target_logits=tl)
            sel[int(cand[bc])] = True
        else:
            he = hn[1:]  # (Tn, D)
            pr = he * ht[None, :]
            ex = np.zeros((tn, 4), dtype=np.float32)
            ex[:, 0] = dist[1:, ti]
            ex[:, 1] = (ftgt == best).astype(np.float32)

            sh = _gelu(tb[None, :] + he @ net.w_sel_own + pr @ net.w_sel_prod + ex @ net.w_sel_ex)
            so = sh @ net.w_sel1 + net.b_sel1  # (Tn, 4)

            if one_source:
                bt = -1
                best_val = np.float32(0.0)
                for t in range(tn):
                    if selok[t] != 0 and so[t, 0] >= np.float32(0.0) and (bt < 0 or so[t, 0] > best_val):
                        bt = t
                        best_val = so[t, 0]
                if bt < 0:
                    return ForwardResult(target_slot=-1, percent=100, selected=sel, target_logits=tl)
                sel[bt] = True
            else:
                sel = (selok != 0) & (so[:, 0] > np.float32(0.0))
                if not np.any(sel):
                    return ForwardResult(target_slot=-1, percent=100, selected=sel, target_logits=tl)

        # Percent head on [global, target]
        pi = np.concatenate((hn[0], ht))[None, :]
        ph = _gelu(pi @ net.w_pct0 + net.b_pct0)
        po = ph @ net.w_pct1 + net.b_pct1
        bi = int(np.argmax(po[0, :20]))
        pct = (bi + 1) * 5

        return ForwardResult(target_slot=best, percent=pct, selected=sel, target_logits=tl)


@functools.lru_cache(maxsize=8)
def load_waffle_nn_model(weights_path: str | Path = DEFAULT_WEIGHTS_PATH) -> WaffleNNModel:
    """Load and cache ``WaffleNNModel`` per process so multiple bot instances share unpacked weights."""
    return WaffleNNModel(Path(weights_path).resolve())
