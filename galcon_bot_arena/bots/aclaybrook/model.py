"""Self-contained PyTorch implementation of AClaybrook Gen 8.5 & Gen 8.6 agents.

Supports:
  - ``Gen8PureAgent`` (Gen 8.5 & Gen 8.6 zero-search policy)
  - ``Gen8SearchV3Agent`` (Gen 8.5 Search v3_clean & Gen 8.6 Search v3 with redirect candidates)
  - ``Gen8MCTSV4Agent`` (Gen 8.6 Search v4 batched PUCT with Search v3 fallback above 20 planets)

Zero runtime imports from external repositories — operates strictly on bundled frozen weights
and ``galcon_bot_arena.sim.GalconSim``.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from galcon_bot_arena.bots.aclaybrook.extract import (
    GEN8_5_PAIR_DIM,
    GEN8_GLOB_DIM,
    GEN8_MAX_FLEETS,
    GEN8_MAX_PLANETS,
    GEN8_MAX_SUBORDERS,
    GEN8_NUM_PCT_BUCKETS,
    GEN8_OPENING_K_MAX,
    GEN8_OPENING_SWAP_T,
    GEN8_SEL_EXTRA_DIM,
    GEN8_TOKEN_DIM,
    EncodedGen8State,
    augment_gen8_batch,
    compute_dynamic_legal_targets,
    compute_gen8_sel_extra_batch,
    eval_heuristic,
    extract_gen8_state,
    stack_gen8_encoded,
)
from galcon_bot_arena.sim import GalconSim, Order, RedirOrder, SendOrder

GEN8_AUX_HORIZONS: Tuple[int, int, int] = (12, 28, 48)
GEN8_MARGIN_HORIZONS: Tuple[int, int, int, int] = (12, 28, 48, 80)

_STEP_REF_CROSS_TICKS = 57.7
_STEP_TICKS_PER_EXTRA = 8.3


def board_step_ticks(width: float, height: float, fleet_speed: float, tick_dt: float) -> int:
    cross = math.hypot(float(width), float(height)) / max(1e-6, float(fleet_speed) * float(tick_dt))
    return int(min(8, max(3, round(4.0 + (cross - _STEP_REF_CROSS_TICKS) / _STEP_TICKS_PER_EXTRA))))


class _SwiGLU(nn.Module):
    def __init__(self, d_model: int, dim_ff: int) -> None:
        super().__init__()
        self.w_gate_up = nn.Linear(d_model, dim_ff * 2)
        self.w_down = nn.Linear(dim_ff, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g, u = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(F.silu(g) * u)


class _RelationalBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dim_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.out_proj = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = _SwiGLU(d_model, dim_ff)
        self.drop_p = float(dropout)

    def forward(self, x: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        H = self.n_heads
        Dh = self.head_dim
        xn = self.norm1(x)
        qkv = self.qkv(xn).view(B, T, 3, H, Dh)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        bias = attn_bias.to(q.dtype) if attn_bias.dtype != q.dtype else attn_bias
        ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, dropout_p=0.0)
        out = self.out_proj(ctx.transpose(1, 2).reshape(B, T, D))
        x = x + out
        x = x + self.ffn(self.norm2(x))
        return x


class GalconGen8Transformer(nn.Module):
    """Unified PyTorch module for AClaybrook Gen 8.5 (2L/96d) and Gen 8.6 (4L/128d)."""

    def __init__(
        self,
        *,
        token_dim: int = GEN8_TOKEN_DIM,
        glob_dim: int = GEN8_GLOB_DIM,
        pair_dim: int = GEN8_5_PAIR_DIM,
        sel_extra_dim: int = GEN8_SEL_EXTRA_DIM,
        d_model: int = 96,
        n_heads: int = 4,
        n_layers: int = 2,
        dim_ff: int = 192,
        num_pct_buckets: int = GEN8_NUM_PCT_BUCKETS,
        num_val_queries: int = 4,
        max_suborders: int = GEN8_MAX_SUBORDERS,
        dropout: float = 0.0,
        per_layer_pair_bias: bool = False,
        midgame_k_max: int = 2,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_layers = int(n_layers)
        self.pair_dim = int(pair_dim)
        self.per_layer_pair_bias = bool(per_layer_pair_bias)
        self.midgame_k_max = max(1, min(int(max_suborders), int(midgame_k_max)))
        self.num_pct_buckets = int(num_pct_buckets)
        self.max_suborders = int(max_suborders)
        self.config: Dict[str, Any] = {
            "token_dim": int(token_dim),
            "glob_dim": int(glob_dim),
            "pair_dim": int(pair_dim),
            "sel_extra_dim": int(sel_extra_dim),
            "d_model": int(d_model),
            "n_heads": int(n_heads),
            "n_layers": int(n_layers),
            "dim_ff": int(dim_ff),
            "num_pct_buckets": int(num_pct_buckets),
            "num_val_queries": int(num_val_queries),
            "max_suborders": int(max_suborders),
            "dropout": float(dropout),
            "per_layer_pair_bias": bool(per_layer_pair_bias),
            "midgame_k_max": int(self.midgame_k_max),
        }

        self.tok_in = nn.Sequential(
            nn.Linear(token_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.glob_in = nn.Sequential(
            nn.Linear(glob_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))

        if self.per_layer_pair_bias:
            self.pair_mlp = nn.Sequential(
                nn.Linear(pair_dim, 24),
                nn.SiLU(),
                nn.Linear(24, n_layers * n_heads),
            )
            self.w_cls_to_ent = nn.Parameter(torch.zeros(n_layers, n_heads))
            self.w_ent_to_cls = nn.Parameter(torch.zeros(n_layers, n_heads))
        else:
            self.pair_mlp = nn.Sequential(
                nn.Linear(pair_dim, 16),
                nn.SiLU(),
                nn.Linear(16, n_heads),
            )
            self.w_cls_to_ent = nn.Parameter(torch.zeros(n_heads))
            self.w_ent_to_cls = nn.Parameter(torch.zeros(n_heads))

        self.layers = nn.ModuleList(
            [_RelationalBlock(d_model, n_heads, dim_ff, dropout=dropout) for _ in range(n_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)

        self.step_emb = nn.Embedding(max(4, max_suborders + 1), d_model)
        self.step_ctx_proj = nn.Linear(4, d_model)

        self.act_gate_head = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.SiLU(),
            nn.Linear(d_model, 1),
        )
        self.step_gate_bias = nn.Parameter(torch.zeros(max(4, max_suborders + 1), dtype=torch.float32))

        self.tgt_head = nn.Sequential(
            nn.Linear(d_model * 2 + 2, d_model),
            nn.SiLU(),
            nn.Linear(d_model, 1),
        )

        self.sel_own_proj = nn.Linear(d_model, d_model)
        self.sel_tgt_proj = nn.Linear(d_model, d_model, bias=False)
        self.sel_prod_proj = nn.Linear(d_model, d_model, bias=False)
        self.sel_ex_proj = nn.Linear(sel_extra_dim, d_model, bias=False)
        self.sel_step_proj = nn.Linear(d_model, d_model, bias=False)

        self.prim_head = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, 1),
        )
        self.sec_head = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, 1),
        )
        self.sec_fleet_bias = nn.Parameter(torch.tensor(-1.0))

        self.pct_head = nn.Sequential(
            nn.Linear(d_model * 3 + sel_extra_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, num_pct_buckets),
        )

        self.val_queries = nn.Parameter(torch.zeros(num_val_queries, d_model))
        self.val_key = nn.Linear(d_model, d_model, bias=False)
        self.val_val = nn.Linear(d_model, d_model, bias=False)
        self.val_wdl_head = nn.Sequential(
            nn.Linear((num_val_queries + 1) * d_model, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, 3),
        )

        self.aux_own_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, len(GEN8_AUX_HORIZONS) * 3),
        )
        self.aux_prod_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, len(GEN8_AUX_HORIZONS)),
        )
        self.aux_margin_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, len(GEN8_MARGIN_HORIZONS) * 2),
        )

    def _build_attn_bias(self, pair_feat: torch.Tensor, tok_mask: torch.Tensor) -> torch.Tensor:
        B, T, _, pf_d = pair_feat.shape
        pf = pair_feat if pf_d == self.pair_dim else pair_feat[..., : self.pair_dim]
        H = self.n_heads
        if self.per_layer_pair_bias:
            L = self.n_layers
            ent_bias = self.pair_mlp(pf).view(B, T, T, L, H).permute(3, 0, 4, 1, 2)
            dtype = ent_bias.dtype
            full_bias = ent_bias.new_zeros((L, B, H, T + 1, T + 1))
            full_bias[:, :, :, 1:, 1:] = ent_bias
            full_bias[:, :, :, 0, 1:] = self.w_cls_to_ent.to(dtype).view(L, 1, H, 1)
            full_bias[:, :, :, 1:, 0] = self.w_ent_to_cls.to(dtype).view(L, 1, H, 1)
            if not (tok_mask.device.type == "cpu" and bool(tok_mask.all())):
                mask_val = -1e4 if dtype == torch.float16 else -1e9
                pad_ent = ~tok_mask
                full_bias[:, :, :, :, 1:] = full_bias[:, :, :, :, 1:].masked_fill(
                    pad_ent[None, :, None, None, :], mask_val
                )
            return full_bias

        ent_bias = self.pair_mlp(pf).permute(0, 3, 1, 2)
        dtype = ent_bias.dtype
        full_bias = ent_bias.new_zeros((B, H, T + 1, T + 1))
        full_bias[:, :, 1:, 1:] = ent_bias
        full_bias[:, :, 0, 1:] = self.w_cls_to_ent.to(dtype).view(1, H, 1)
        full_bias[:, :, 1:, 0] = self.w_ent_to_cls.to(dtype).view(1, H, 1)
        if not (tok_mask.device.type == "cpu" and bool(tok_mask.all())):
            mask_val = -1e4 if dtype == torch.float16 else -1e9
            pad_ent = ~tok_mask
            full_bias[:, :, :, 1:] = full_bias[:, :, :, 1:].masked_fill(pad_ent[:, None, None, :], mask_val)
        return full_bias

    def encode(
        self,
        tok8: torch.Tensor,
        pair_feat: torch.Tensor,
        glob8: torch.Tensor,
        tok_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        cls_emb = self.glob_in(glob8).unsqueeze(1) + self.cls_token
        ent_emb = self.tok_in(tok8)
        x = torch.cat([cls_emb, ent_emb], dim=1)
        attn_bias = self._build_attn_bias(pair_feat, tok_mask)
        if self.per_layer_pair_bias:
            for li, layer in enumerate(self.layers):
                x = layer(x, attn_bias[li])
        else:
            for layer in self.layers:
                x = layer(x, attn_bias)
        x = self.final_norm(x)
        return x[:, 0], x[:, 1:]

    def make_step_cls(self, h_cls: torch.Tensor, step_k: int, step_summary: torch.Tensor) -> torch.Tensor:
        k_idx = min(int(step_k), self.step_emb.num_embeddings - 1)
        return h_cls + self.step_emb.weight[k_idx].unsqueeze(0) + self.step_ctx_proj(step_summary.to(h_cls.dtype))

    def decode_gate_and_target(
        self,
        h_cls_k: torch.Tensor,
        h_ent: torch.Tensor,
        planet_mask: torch.Tensor,
        legal_target_mask: torch.Tensor,
        step_k: int,
        committed_to_tgt: Optional[torch.Tensor] = None,
        used_tgt: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, P = planet_mask.shape
        hp = h_ent[:, :P]
        eff_mask = planet_mask & legal_target_mask
        eff_f = eff_mask.to(hp.dtype).unsqueeze(-1)
        any_legal = eff_mask.any(dim=-1)

        neg_big = torch.full_like(hp, -1e4 if hp.dtype == torch.float16 else -1e9)
        hp_legal_max = torch.where(eff_mask.unsqueeze(-1), hp, neg_big).max(dim=1).values
        hp_legal_max = torch.where(any_legal.unsqueeze(-1), hp_legal_max, torch.zeros_like(hp_legal_max))
        hp_legal_mean = (hp * eff_f).sum(dim=1) / eff_f.sum(dim=1).clamp(min=1.0)

        k_idx = min(int(step_k), self.step_gate_bias.numel() - 1)
        gate_logit = self.act_gate_head(torch.cat([h_cls_k, hp_legal_max, hp_legal_mean], dim=-1)).squeeze(-1)
        gate_logit = gate_logit + self.step_gate_bias[k_idx]
        gate_logit = torch.where(any_legal, gate_logit, torch.full_like(gate_logit, -20.0))

        comm_col = (
            (committed_to_tgt / 100.0).clamp(0.0, 5.0).unsqueeze(-1).to(hp.dtype)
            if committed_to_tgt is not None
            else torch.zeros((B, P, 1), dtype=hp.dtype, device=hp.device)
        )
        used_col = (
            used_tgt.to(hp.dtype).unsqueeze(-1)
            if used_tgt is not None
            else torch.zeros((B, P, 1), dtype=hp.dtype, device=hp.device)
        )
        tgt_in = torch.cat([hp, h_cls_k.unsqueeze(1).expand(B, P, -1), comm_col, used_col], dim=-1)
        tgt_logits = self.tgt_head(tgt_in).squeeze(-1)
        mask_val = -1e4 if tgt_logits.dtype == torch.float16 else -1e9
        tgt_logits = tgt_logits.masked_fill(~eff_mask, mask_val)
        return gate_logit, tgt_logits

    def decode_sources(
        self,
        h_cls_k: torch.Tensor,
        h_ent: torch.Tensor,
        target_slot: torch.Tensor,
        sel_extra: torch.Tensor,
        legal_sel: torch.Tensor,
        max_p: int,
        *,
        h_own: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = h_ent.shape
        safe_slot = target_slot.clamp(0, T - 1)
        h_tgt = h_ent[torch.arange(B, device=h_ent.device), safe_slot]

        own_proj = h_own if h_own is not None else self.sel_own_proj(h_ent)
        pair = (
            own_proj
            + self.sel_tgt_proj(h_tgt).unsqueeze(1)
            + self.sel_prod_proj(h_ent * h_tgt.unsqueeze(1))
            + self.sel_ex_proj(sel_extra.to(h_ent.dtype))
            + self.sel_step_proj(h_cls_k).unsqueeze(1)
        )
        prim_logits = self.prim_head(pair).squeeze(-1)
        sec_logits = self.sec_head(pair).squeeze(-1)
        if T > max_p:
            sec_logits = torch.cat(
                [sec_logits[:, :max_p], sec_logits[:, max_p:] + self.sec_fleet_bias.to(sec_logits.dtype)],
                dim=1,
            )
        mask_val = -1e4 if prim_logits.dtype == torch.float16 else -1e9
        prim_logits = prim_logits.masked_fill(~legal_sel, mask_val)
        sec_logits = sec_logits.masked_fill(~legal_sel, -20.0)
        return prim_logits, sec_logits

    def decode_pct(
        self,
        h_cls_k: torch.Tensor,
        h_ent: torch.Tensor,
        target_slot: torch.Tensor,
        prim_slot: torch.Tensor,
        sel_extra: torch.Tensor,
    ) -> torch.Tensor:
        B, T, _ = h_ent.shape
        b_idx = torch.arange(B, device=h_ent.device)
        h_tgt = h_ent[b_idx, target_slot.clamp(0, T - 1)]
        h_prim = h_ent[b_idx, prim_slot.clamp(0, T - 1)]
        ex_prim = sel_extra[b_idx, prim_slot.clamp(0, T - 1)].to(h_ent.dtype)
        return self.pct_head(torch.cat([h_tgt, h_prim, h_cls_k, ex_prim], dim=-1))

    def decode_wdl_logits(self, h_cls: torch.Tensor, h_ent: torch.Tensor, tok_mask: torch.Tensor) -> torch.Tensor:
        B, _, D = h_ent.shape
        k = self.val_key(h_ent)
        v = self.val_val(h_ent)
        q_logits = torch.einsum("qd,btd->bqt", self.val_queries.to(k.dtype), k) * (D ** -0.5)
        if not (tok_mask.device.type == "cpu" and bool(tok_mask.all())):
            mask_val = -1e4 if q_logits.dtype == torch.float16 else -1e9
            q_logits = q_logits.masked_fill(~tok_mask.unsqueeze(1), mask_val)
        q_pool = torch.matmul(F.softmax(q_logits, dim=-1), v).reshape(B, -1)
        return self.val_wdl_head(torch.cat([q_pool, h_cls], dim=-1))

    def decode_value_only(
        self, h_cls: torch.Tensor, h_ent: torch.Tensor, tok_mask: torch.Tensor, *, wdl_temp: float = 1.0
    ) -> torch.Tensor:
        wdl_logits = self.decode_wdl_logits(h_cls, h_ent, tok_mask)
        if wdl_temp != 1.0:
            wdl_logits = wdl_logits / float(wdl_temp)
        wdl_p = F.softmax(wdl_logits.float(), dim=-1)
        return (wdl_p[:, 2] - wdl_p[:, 0]).clamp(-1.0, 1.0)


def _build_from_cfg_and_sd(cfg: Dict[str, Any], sd: Dict[str, torch.Tensor], device: torch.device) -> GalconGen8Transformer:
    allowed = {
        "token_dim", "glob_dim", "pair_dim", "sel_extra_dim", "d_model", "n_heads",
        "n_layers", "dim_ff", "num_pct_buckets", "num_val_queries", "max_suborders",
        "dropout", "per_layer_pair_bias", "midgame_k_max",
    }
    kw = {k: v for k, v in cfg.items() if k in allowed}
    m = GalconGen8Transformer(**kw)
    m.load_state_dict(sd, strict=False)
    m.to(device)
    m.eval()
    return m


def load_gen8_bundle(
    checkpoint_path: str | Path,
    *,
    device: str | torch.device = "cpu",
) -> Tuple[GalconGen8Transformer, Optional[GalconGen8Transformer], float, Dict[str, Any]]:
    dev = torch.device(device)
    ck = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    main_model = _build_from_cfg_and_sd(dict(ck["model_config"]), ck["model_state_dict"], dev)
    opening_model: Optional[GalconGen8Transformer] = None
    if ck.get("opening_model_state_dict") is not None:
        ocfg = dict(ck.get("opening_model_config") or ck["model_config"])
        opening_model = _build_from_cfg_and_sd(ocfg, ck["opening_model_state_dict"], dev)
    swap_t = float(ck.get("opening_swap_t", GEN8_OPENING_SWAP_T))
    return main_model, opening_model, swap_t, dict(ck.get("meta") or {})


def _decode_suborders_to_orders(
    sim: GalconSim,
    enc: EncodedGen8State,
    suborders: Sequence[Tuple[int, int, np.ndarray]],
) -> List[Order]:
    p_cnt = len(enc.planet_ids)
    rem_ships = enc.raw_ships[:p_cnt].astype(np.float64).copy()
    used_f = np.zeros(len(enc.fleet_ids), dtype=np.bool_)
    orders: List[Order] = []
    for tgt_slot, pct_bucket, sel_bits in suborders:
        if tgt_slot < 0 or tgt_slot >= p_cnt:
            continue
        dst_id = int(enc.planet_ids[tgt_slot])
        pct = max(5, min(100, (int(pct_bucket) + 1) * 5))
        for i in range(p_cnt):
            if i == tgt_slot or not sel_bits[i]:
                continue
            sent = float(math.floor(rem_ships[i] * pct / 100.0 + 0.5))
            if sent >= 1.0 - 1e-9 and rem_ships[i] >= 1.0 - 1e-9:
                orders.append(SendOrder(src_id=int(enc.planet_ids[i]), dst_id=dst_id, percent=pct))
                rem_ships[i] = max(0.0, rem_ships[i] - sent)
        if sim.allow_redirect:
            for k, fid in enumerate(enc.fleet_ids):
                if used_f[k] or not sel_bits[p_cnt + k]:
                    continue
                fl = sim.fleets.get(fid)
                if fl is not None and fl.owner == enc.player and int(fl.target) != dst_id:
                    orders.append(RedirOrder(fleet_id=int(fid), dst_id=dst_id))
                    used_f[k] = True
    return orders


def _orders_to_suborders(
    enc: EncodedGen8State,
    orders: Sequence[Order],
    *,
    k_max: int = GEN8_MAX_SUBORDERS,
) -> List[Tuple[int, int, np.ndarray]]:
    """Group arbitrary orders by destination into up to ``k_max`` Gen 8 sub-orders (d29f288)."""
    p_cnt = len(enc.planet_ids)
    f_cnt = len(enc.fleet_ids)
    tn = p_cnt + f_cnt
    pid_to_slot = {int(pid): i for i, pid in enumerate(enc.planet_ids)}
    fid_to_slot = {int(fid): p_cnt + k for k, fid in enumerate(enc.fleet_ids)}

    grouped: Dict[int, Tuple[List[int], List[int], List[int]]] = {}
    order_dsts: List[int] = []
    for o in orders:
        dst_slot = pid_to_slot.get(int(o.dst_id), -1)
        if dst_slot < 0:
            continue
        if dst_slot not in grouped:
            if len(order_dsts) >= k_max:
                continue
            grouped[dst_slot] = ([], [], [])
            order_dsts.append(dst_slot)
        src_l, pct_l, fl_l = grouped[dst_slot]
        if isinstance(o, SendOrder):
            s_slot = pid_to_slot.get(int(o.src_id), -1)
            if 0 <= s_slot < p_cnt and s_slot != dst_slot:
                src_l.append(s_slot)
                pct_l.append(int(o.percent))
        elif isinstance(o, RedirOrder):
            f_slot = fid_to_slot.get(int(o.fleet_id), -1)
            if p_cnt <= f_slot < tn:
                fl_l.append(f_slot)

    out: List[Tuple[int, int, np.ndarray]] = []
    for dst_slot in order_dsts:
        src_l, pct_l, fl_l = grouped[dst_slot]
        sel = np.zeros(tn, dtype=np.bool_)
        for s in src_l:
            sel[s] = True
        for f in fl_l:
            sel[f] = True
        if not np.any(sel):
            continue
        if pct_l:
            w_sum = sum(max(1.0, float(enc.raw_ships[s])) for s in src_l)
            avg_pct = sum(max(1.0, float(enc.raw_ships[s])) * p for s, p in zip(src_l, pct_l)) / max(1.0, w_sum)
            pb = max(0, min(GEN8_NUM_PCT_BUCKETS - 1, int(round(avg_pct / 5.0)) - 1))
        else:
            pb = 9
        out.append((dst_slot, pb, sel))
    return out


def _orders_canonical_key(orders: Sequence[Order]) -> Tuple[Tuple[int, int, int, int], ...]:
    items: List[Tuple[int, int, int, int]] = []
    for o in orders:
        if isinstance(o, SendOrder):
            items.append((0, int(o.src_id), int(o.dst_id), int(o.percent)))
        elif isinstance(o, RedirOrder):
            items.append((1, int(o.fleet_id), int(o.dst_id), 0))
    items.sort()
    return tuple(items)


def _combine_disjoint_orders(primary: List[Order], secondary: List[Order]) -> List[Order]:
    used_pl = {int(o.src_id) for o in primary if isinstance(o, SendOrder)}
    used_fl = {int(o.fleet_id) for o in primary if isinstance(o, RedirOrder)}
    out = list(primary)
    for o in secondary:
        if isinstance(o, SendOrder) and int(o.src_id) not in used_pl:
            out.append(o)
            used_pl.add(int(o.src_id))
        elif isinstance(o, RedirOrder) and int(o.fleet_id) not in used_fl:
            out.append(o)
            used_fl.add(int(o.fleet_id))
    return out


def _make_tick0_split_candidate(sim: GalconSim, player: int) -> List[Order]:
    if float(sim.tick) * float(sim.tick_dt) >= 6.0:
        return []
    own_pl = [p for p in sim.planets.values() if p.owner == player and float(p.ships) >= 25.0]
    if not own_pl:
        return []
    home = max(own_pl, key=lambda p: float(p.ships))
    speed = max(1.0, float(sim.fleet_speed))
    inc_my: Dict[int, float] = {}
    for fl in sim.fleets.values():
        if fl.owner == player:
            inc_my[int(fl.target)] = inc_my.get(int(fl.target), 0.0) + float(fl.ships)
    cands: List[Tuple[float, Any, float]] = []
    for p in sim.planets.values():
        if p.owner != 0:
            continue
        need = float(p.ships) - inc_my.get(int(p.id), 0.0) + 2.0
        if need <= 0.5 or need > float(home.ships) * 0.70:
            continue
        dist = math.hypot(float(p.x) - float(home.x), float(p.y) - float(home.y))
        eta = max(0.0, dist - float(p.radius) - float(home.radius)) / speed
        if eta > 8.5:
            continue
        roi = (float(p.production) + 12.0) / (need + 5.0 * eta + 6.0)
        cands.append((roi, p, need))
    cands.sort(key=lambda x: -x[0])
    orders: List[Order] = []
    rem = float(home.ships)
    for _, p, need in cands[:3]:
        if rem < need + 8.0:
            continue
        pct = max(5, min(95, int(round((need / max(1.0, rem)) * 20.0)) * 5))
        sent = math.floor(rem * (pct / 100.0) + 0.5)
        if sent >= need * 0.85 and rem - sent >= 4.0:
            orders.append(SendOrder(src_id=int(home.id), dst_id=int(p.id), percent=pct))
            rem -= sent
    return orders if len(orders) >= 2 else []


def _make_tactical_redirect_candidate(
    sim: GalconSim,
    player: int,
    ar_orders: List[Order],
    enc: EncodedGen8State,
    tok8: torch.Tensor,
    max_p: int,
) -> List[Order]:
    if not bool(sim.allow_redirect):
        return []
    p_cnt = len(enc.planet_ids)
    f_cnt = len(enc.fleet_ids)
    if p_cnt == 0 or f_cnt == 0 or tok8.shape[1] <= max_p:
        return []
    f_avail = min(f_cnt, int(tok8.shape[1]) - max_p)
    if f_avail <= 0:
        return []

    t8 = tok8[0].detach().cpu().numpy()
    proj8 = t8[:p_cnt, 28] * 100.0
    tneed = t8[:p_cnt, 34] * 100.0
    fl_surp = t8[max_p : max_p + f_avail, 41]
    fl_crit = t8[max_p : max_p + f_avail, 45]
    pid_to_slot = {int(pid): idx for idx, pid in enumerate(enc.planet_ids)}
    spd = max(1.0, float(sim.fleet_speed))

    div_fleets: List[Tuple[int, float, int, int, Any]] = []
    for fi in range(f_avail):
        fid = int(enc.fleet_ids[fi])
        fl = sim.fleets.get(fid)
        if fl is None or fl.owner != player:
            continue
        sh_f = float(fl.ships)
        if sh_f < 3.0:
            continue
        ct = pid_to_slot.get(int(fl.target), -1)
        is_surplus = float(fl_surp[fi]) > 0.5
        is_doomed = (float(fl_crit[fi]) < 0.5) and (0 <= ct < p_cnt) and (float(proj8[ct]) < -4.0)
        if is_surplus or is_doomed:
            div_fleets.append((2, sh_f, fid, ct, fl))
        elif sh_f >= 4.0:
            div_fleets.append((1, sh_f, fid, ct, fl))
    if not div_fleets:
        return []
    div_fleets.sort(key=lambda x: (-x[0], -x[1]))

    best_score = -1.0
    best_pid = -1
    best_fids: List[int] = []
    for pj in range(p_cnt):
        if not enc.legal_targets[pj]:
            continue
        pid = int(enc.planet_ids[pj])
        p = sim.planets.get(pid)
        if p is None:
            continue
        avail_f = [(prio, sh_f, fid, fl) for prio, sh_f, fid, ct, fl in div_fleets if ct != pj]
        if not avail_f:
            continue
        pr8_j = float(proj8[pj])
        need_j = float(tneed[pj])
        is_rescue = (p.owner == player) and (pr8_j < -1.0)
        if not is_rescue and p.owner == player:
            continue
        target_need = (-pr8_j + 2.0) if is_rescue else (need_j + 2.0)
        chosen: List[int] = []
        tot_sh = 0.0
        eta_sum = 0.0
        has_free = False
        for prio, sh_f, fid, fl in avail_f[:3]:
            chosen.append(fid)
            tot_sh += sh_f
            if prio >= 2:
                has_free = True
            d_f = math.hypot(float(p.x) - float(fl.x), float(p.y) - float(fl.y))
            eta_sum += max(0.25, max(0.0, d_f - float(p.radius) - 4.0) / spd)
            if tot_sh >= target_need * 1.15:
                break
        if not chosen:
            continue
        mean_eta = eta_sum / len(chosen)
        if is_rescue:
            if tot_sh + pr8_j < -3.0:
                continue
            sc = 100.0 + (float(p.production) + 15.0) / (mean_eta + 1.5)
        else:
            min_cov = 0.60 if has_free else 0.85
            if target_need < 1.0 or tot_sh < target_need * min_cov:
                continue
            sc = (float(p.production) + 10.0) / ((target_need + 6.0) * (mean_eta + 1.5))
            if has_free:
                sc *= 1.5
        if sc > best_score:
            best_score = sc
            best_pid = pid
            best_fids = chosen

    if best_pid < 0 or not best_fids:
        return []
    used_fids = set(best_fids)
    out: List[Order] = [o for o in ar_orders if not (isinstance(o, RedirOrder) and int(o.fleet_id) in used_fids)]
    for fid in best_fids:
        out.append(RedirOrder(fleet_id=fid, dst_id=best_pid))
    return out


class Gen8PureAgent:
    """Zero-search autoregressive policy agent for Gen 8.5 & Gen 8.6."""

    def __init__(
        self,
        *,
        model: GalconGen8Transformer,
        opening_model: Optional[GalconGen8Transformer] = None,
        opening_swap_t: float = GEN8_OPENING_SWAP_T,
        gate_bias: float = 0.0,
        gate_threshold: float = 0.50,
        sel_threshold: float = 0.50,
        redir_threshold: float = 0.50,
        opening_k_max: int = GEN8_OPENING_K_MAX,
        midgame_k_max: Optional[int] = None,
        use_v2_norm: bool = False,
        device: str | torch.device = "cpu",
    ) -> None:
        self.main_model = model
        self.opening_model = opening_model
        self.opening_swap_t = float(opening_swap_t)
        self.gate_bias = float(gate_bias)
        self.gate_threshold = float(gate_threshold)
        self.sel_threshold = float(sel_threshold)
        self.redir_threshold = float(redir_threshold)
        self.opening_k_max = max(1, min(GEN8_MAX_SUBORDERS, int(opening_k_max)))
        eff_mid = int(model.config.get("midgame_k_max", 2)) if midgame_k_max is None else int(midgame_k_max)
        self.midgame_k_max = max(1, min(GEN8_MAX_SUBORDERS, eff_mid))
        self.use_v2_norm = bool(use_v2_norm)
        self.device = torch.device(device)
        self._mirror_cache: Dict[Tuple[object, ...], Tuple[bool, bool]] = {}
        self.last_value: Optional[float] = None

    def _glob11_max_fleets(self) -> Optional[int]:
        return GEN8_MAX_FLEETS if self.use_v2_norm else None

    def reset(self) -> None:
        self._mirror_cache.clear()
        self.last_value = None

    @torch.inference_mode()
    def eval_value(self, sim: GalconSim, player: int) -> float:
        if not any(p.owner == player for p in sim.planets.values()) and not any(
            fl.owner == player for fl in sim.fleets.values()
        ):
            return -1.0
        mx, my = self._get_mirror(sim, player)
        enc = extract_gen8_state(
            sim, player, mirror_x=mx, mirror_y=my, glob11_max_fleets=self._glob11_max_fleets()
        )
        if not enc.planet_ids:
            return 0.0
        batch = stack_gen8_encoded([enc], self.device)
        tok8, glob8, pair = augment_gen8_batch(
            batch["tok"], batch["coords"], batch["ftgt"], batch["glob"],
            batch["tok_mask"], batch["planet_mask"], batch["raw_ships"],
            batch["raw_x"], batch["raw_y"], batch["raw_p_rad"],
            batch["raw_p_ships"], batch["raw_p_own_sign"],
            batch["map_diag"], batch["fleet_speed"],
            fp16_surplus_cmp=self.use_v2_norm,
        )
        net = self.active_model(sim)
        h_cls, h_ent = net.encode(tok8, pair, glob8, batch["tok_mask"])
        v = float(net.decode_value_only(h_cls, h_ent, batch["tok_mask"])[0].item())
        return max(-1.0, min(1.0, v))

    def active_model(self, sim: GalconSim) -> GalconGen8Transformer:
        if self.opening_model is not None and float(sim.tick) * float(sim.tick_dt) < self.opening_swap_t:
            return self.opening_model
        return self.main_model

    def _get_mirror(self, sim: GalconSim, player: int) -> Tuple[bool, bool]:
        pids = sorted(sim.planets.keys())
        if pids:
            p0 = sim.planets[pids[0]]
            p1 = sim.planets[pids[1]] if len(pids) > 1 else p0
            p_last = sim.planets[pids[-1]]
            key: Tuple[object, ...] = (
                round(float(sim.width), 2), round(float(sim.height), 2), len(pids),
                pids[0], round(float(p0.x), 2), round(float(p0.y), 2),
                pids[1] if len(pids) > 1 else -1, round(float(p1.x), 2), round(float(p1.y), 2),
                pids[-1], round(float(p_last.x), 2), round(float(p_last.y), 2),
                int(player),
            )
        else:
            key = (id(sim), int(player))
        if sim.tick == 0 or key not in self._mirror_cache:
            own_pl = [sim.planets[pid] for pid in pids if sim.planets[pid].owner == player]
            if own_pl:
                home = max(own_pl, key=lambda p: float(p.production))
                mx = float(home.x) > float(sim.width) * 0.5
                my = float(home.y) > float(sim.height) * 0.5
            else:
                mx, my = False, False
            self._mirror_cache[key] = (mx, my)
        return self._mirror_cache[key]

    def _decode_ar_suborders(
        self,
        enc: EncodedGen8State,
        h_cls: torch.Tensor,
        h_ent: torch.Tensor,
        tok8: torch.Tensor,
        batch: Dict[str, Any],
        *,
        k_max: int,
        force_first_target: Optional[int] = None,
        model: Optional[GalconGen8Transformer] = None,
    ) -> Tuple[List[Tuple[int, int, np.ndarray]], float, torch.Tensor, torch.Tensor]:
        net = self.main_model if model is None else model
        max_p = int(batch["max_p"])
        T = int(h_ent.shape[1])
        dev = self.device

        rem_ships = batch["raw_ships"].clone()
        init_my_ships = (rem_ships[:, :max_p] * (batch["raw_p_own_sign"] > 0.5).float()).sum(dim=1).clamp(min=1.0)
        used_tgt = torch.zeros((1, max_p), dtype=torch.bool, device=dev)
        used_fleet = torch.zeros((1, T), dtype=torch.bool, device=dev)
        committed = torch.zeros((1, max_p), dtype=torch.float32, device=dev)

        h_own = net.sel_own_proj(h_ent)
        open_smooth = torch.exp(-batch["glob"][:, 0] * 6.0)
        suborders: List[Tuple[int, int, np.ndarray]] = []
        tot_lp = 0.0
        first_gate_l: Optional[torch.Tensor] = None
        first_tgt_l: Optional[torch.Tensor] = None

        for k in range(k_max):
            lt_k = compute_dynamic_legal_targets(
                batch["planet_mask"], batch["sel_mask"], rem_ships, used_tgt, used_fleet, batch["ftgt"], max_p
            )
            if not bool(lt_k.any().item()):
                break
            rem_my = (rem_ships[:, :max_p] * (batch["raw_p_own_sign"] > 0.5).float()).sum(dim=1)
            lt_denom = float(GEN8_MAX_PLANETS) if self.use_v2_norm else float(max(1, max_p))
            step_sum = torch.stack(
                [
                    (rem_my / init_my_ships).clamp(0.0, 1.0),
                    (committed.sum(dim=1) / 100.0).clamp(0.0, 5.0),
                    lt_k.float().sum(dim=1) / lt_denom,
                    open_smooth,
                ],
                dim=-1,
            )
            h_cls_k = net.make_step_cls(h_cls, k, step_sum)
            gate_l, tgt_l = net.decode_gate_and_target(
                h_cls_k, h_ent, batch["planet_mask"], lt_k, k, committed_to_tgt=committed, used_tgt=used_tgt
            )
            if k == 0:
                if self.gate_bias != 0.0:
                    gate_l = gate_l + self.gate_bias
                first_gate_l = gate_l
                first_tgt_l = tgt_l

            tgt_lp_all = F.log_softmax(tgt_l.float(), dim=-1)
            if force_first_target is not None and k == 0:
                tgt_slot = int(force_first_target)
                tot_lp += float(F.logsigmoid(gate_l[0]).item() + tgt_lp_all[0, tgt_slot].item())
            else:
                p_act = float(torch.sigmoid(gate_l[0]).item())
                if p_act < self.gate_threshold:
                    tot_lp += float(F.logsigmoid(-gate_l[0]).item())
                    break
                tot_lp += float(F.logsigmoid(gate_l[0]).item())
                tgt_slot = int(torch.argmax(tgt_l[0]).item())
                tot_lp += float(tgt_lp_all[0, tgt_slot].item())

            tgt_t = torch.tensor([tgt_slot], dtype=torch.long, device=dev)
            sel_ex, legal_sel = compute_gen8_sel_extra_batch(
                tgt_t, rem_ships, batch["raw_ships"], batch["raw_x"], batch["raw_y"],
                batch["raw_p_rad"], batch["raw_p_ships"], batch["raw_p_own_sign"],
                batch["ftgt"], batch["sel_mask"], used_fleet, tok8, committed,
                batch["map_diag"], batch["fleet_speed"], max_p,
            )
            if not bool(legal_sel[0].any().item()):
                break
            prim_l, sec_l = net.decode_sources(h_cls_k, h_ent, tgt_t, sel_ex, legal_sel, max_p, h_own=h_own)
            prim_i = int(torch.argmax(prim_l[0]).item())
            prim_t = torch.tensor([prim_i], dtype=torch.long, device=dev)
            pct_l = net.decode_pct(h_cls_k, h_ent, tgt_t, prim_t, sel_ex)
            pct_b = int(torch.argmax(pct_l[0]).item())

            sec_p = torch.sigmoid(sec_l[0]).cpu().numpy()
            leg_np = legal_sel[0].cpu().numpy()
            sel_bits = np.zeros(T, dtype=np.bool_)
            sel_bits[:max_p] = leg_np[:max_p] & (sec_p[:max_p] >= self.sel_threshold)
            if T > max_p:
                sel_bits[max_p:] = leg_np[max_p:] & (sec_p[max_p:] >= self.redir_threshold)
            sel_bits[prim_i] = True
            suborders.append((tgt_slot, pct_b, sel_bits))

            used_tgt[0, tgt_slot] = True
            pct_val = float((pct_b + 1) * 5)
            comm_add = 0.0
            for i in range(max_p):
                if sel_bits[i]:
                    sh_i = float(rem_ships[0, i].item())
                    sent = math.floor(sh_i * (pct_val / 100.0) + 0.5)
                    rem_ships[0, i] = max(0.0, sh_i - sent)
                    comm_add += sent
            if T > max_p:
                for ti in range(max_p, T):
                    if sel_bits[ti]:
                        used_fleet[0, ti] = True
                        comm_add += float(rem_ships[0, ti].item())
            committed[0, tgt_slot] += comm_add

        if first_gate_l is None:
            first_gate_l = torch.tensor([-20.0], device=dev)
            first_tgt_l = torch.full((1, max_p), -1e9, device=dev)
        return suborders, tot_lp, first_gate_l, first_tgt_l

    @torch.inference_mode()
    def act(self, sim: GalconSim, player: int) -> List[Order]:
        if not any(p.owner == player for p in sim.planets.values()) and not any(
            fl.owner == player for fl in sim.fleets.values()
        ):
            return []
        mx, my = self._get_mirror(sim, player)
        enc = extract_gen8_state(
            sim, player, mirror_x=mx, mirror_y=my, glob11_max_fleets=self._glob11_max_fleets()
        )
        if not enc.planet_ids or not np.any(enc.legal_targets):
            return []
        batch = stack_gen8_encoded([enc], self.device)
        tok8, glob8, pair = augment_gen8_batch(
            batch["tok"], batch["coords"], batch["ftgt"], batch["glob"],
            batch["tok_mask"], batch["planet_mask"], batch["raw_ships"],
            batch["raw_x"], batch["raw_y"], batch["raw_p_rad"],
            batch["raw_p_ships"], batch["raw_p_own_sign"],
            batch["map_diag"], batch["fleet_speed"],
            fp16_surplus_cmp=self.use_v2_norm,
        )
        net = self.active_model(sim)
        h_cls, h_ent = net.encode(tok8, pair, glob8, batch["tok_mask"])
        v = float(net.decode_value_only(h_cls, h_ent, batch["tok_mask"])[0].item())
        self.last_value = max(-1.0, min(1.0, v))
        match_t = float(sim.tick) * float(sim.tick_dt)
        k_max = self.opening_k_max if match_t < self.opening_swap_t else self.midgame_k_max
        subs, _, _, _ = self._decode_ar_suborders(enc, h_cls, h_ent, tok8, batch, k_max=k_max, model=net)
        if not subs:
            return []
        return _decode_suborders_to_orders(sim, enc, subs)


class Gen8SearchV3Agent(Gen8PureAgent):
    """Opening-aware 1-ply + active 2-ply reactive override search (Gen 8.5 & Gen 8.6)."""

    def __init__(
        self,
        *,
        model: GalconGen8Transformer,
        opening_model: Optional[GalconGen8Transformer] = None,
        opening_swap_t: float = GEN8_OPENING_SWAP_T,
        search_start_t: float = 2.0,
        top_k: int = 3,
        max_candidates: Optional[int] = None,
        enable_v3_redirect_cands: Optional[bool] = None,
        rollout_horizon_open: int = 10,
        rollout_horizon_mid: int = 8,
        heur_horizon: int = 24,
        val_weight: float = 0.95,
        val_weight_open: float = 0.88,
        wdl_temp: float = 1.0,
        prior_weight: float = 0.025,
        conf_skip_prob: float = 0.94,
        enable_opp_reply: bool = True,
        enable_2ply_tiebreak: bool = True,
        override_margin_1ply: float = 0.035,
        override_margin_2ply: float = 0.025,
        ply2_step: int = 3,
        ply2_horizon: int = 6,
        device: str | torch.device = "cpu",
        **kwargs: Any,
    ) -> None:
        super().__init__(
            model=model,
            opening_model=opening_model,
            opening_swap_t=opening_swap_t,
            device=device,
            **kwargs,
        )
        is_gen86 = bool(model.per_layer_pair_bias or model.pair_dim >= 10)
        self.search_start_t = float(search_start_t)
        self.top_k = max(2, int(top_k))
        self.max_candidates = int(max_candidates) if max_candidates is not None else (8 if is_gen86 else 6)
        self.enable_v3_redirect_cands = (
            bool(enable_v3_redirect_cands) if enable_v3_redirect_cands is not None else is_gen86
        )
        self.rollout_horizon_open = int(rollout_horizon_open)
        self.rollout_horizon_mid = int(rollout_horizon_mid)
        self.heur_horizon = int(heur_horizon)
        self.val_weight = float(val_weight)
        self.val_weight_open = float(val_weight_open)
        self.wdl_temp = float(wdl_temp)
        self.prior_weight = float(prior_weight)
        self.conf_skip_prob = float(conf_skip_prob)
        self.enable_opp_reply = bool(enable_opp_reply)
        self.enable_2ply_tiebreak = bool(enable_2ply_tiebreak)
        self.override_margin_1ply = float(override_margin_1ply)
        self.override_margin_2ply = float(override_margin_2ply)
        self.ply2_step = int(ply2_step)
        self.ply2_horizon = int(ply2_horizon)

    def _eval_leaves_batch(
        self,
        sims_and_cis: Sequence[Tuple[int, GalconSim]],
        player: int,
        mx: bool,
        my: bool,
        vw: float,
    ) -> Dict[int, float]:
        val_by_ci: Dict[int, float] = {}
        live_cis: List[int] = []
        live_encs: List[EncodedGen8State] = []
        live_heurs: List[float] = []
        for ci, ws in sims_and_cis:
            if ws.done:
                w = int(ws.winner())
                val_by_ci[ci] = 2.0 if w == player else (0.0 if w == 0 else -2.0)
            else:
                live_cis.append(ci)
                live_encs.append(
                    extract_gen8_state(ws, player, mirror_x=mx, mirror_y=my, glob11_max_fleets=GEN8_MAX_FLEETS)
                )
                live_heurs.append(eval_heuristic(ws, player, self.heur_horizon))
        if live_encs:
            lb = stack_gen8_encoded(live_encs, self.device)
            ltok8, lglob8, lpair = augment_gen8_batch(
                lb["tok"], lb["coords"], lb["ftgt"], lb["glob"],
                lb["tok_mask"], lb["planet_mask"], lb["raw_ships"],
                lb["raw_x"], lb["raw_y"], lb["raw_p_rad"],
                lb["raw_p_ships"], lb["raw_p_own_sign"],
                lb["map_diag"], lb["fleet_speed"],
                fp16_surplus_cmp=self.use_v2_norm,
            )
            lh_cls, lh_ent = self.main_model.encode(ltok8, lpair, lglob8, lb["tok_mask"])
            v_np = self.main_model.decode_value_only(
                lh_cls, lh_ent, lb["tok_mask"], wdl_temp=self.wdl_temp
            ).cpu().numpy()
            for j, ci in enumerate(live_cis):
                val_by_ci[ci] = vw * float(v_np[j]) + (1.0 - vw) * float(live_heurs[j])
        return val_by_ci

    def _search_root(self, sim: GalconSim, player: int) -> Tuple[Optional[List[Order]], Optional[Dict[str, Any]]]:
        match_t = float(sim.tick) * float(sim.tick_dt)
        if match_t < self.search_start_t:
            return Gen8PureAgent.act(self, sim, player), None
        if not any(p.owner == player for p in sim.planets.values()) and not any(
            fl.owner == player for fl in sim.fleets.values()
        ):
            return [], None

        mx, my = self._get_mirror(sim, player)
        enc = extract_gen8_state(
            sim, player, mirror_x=mx, mirror_y=my, glob11_max_fleets=self._glob11_max_fleets()
        )
        p_cnt = len(enc.planet_ids)
        if p_cnt == 0 or not np.any(enc.legal_targets):
            return [], None

        opp_player = 2 if player == 1 else 1
        net = self.active_model(sim)
        k_max = self.opening_k_max if match_t < self.opening_swap_t else self.midgame_k_max

        use_opp = False
        opp_enc: Optional[EncodedGen8State] = None
        if self.enable_opp_reply and (
            any(p.owner == opp_player for p in sim.planets.values())
            or any(fl.owner == opp_player for fl in sim.fleets.values())
        ):
            omx, omy = self._get_mirror(sim, opp_player)
            cand_opp = extract_gen8_state(
                sim, opp_player, mirror_x=omx, mirror_y=omy, glob11_max_fleets=self._glob11_max_fleets()
            )
            if len(cand_opp.planet_ids) > 0 and np.any(cand_opp.legal_targets):
                opp_enc = cand_opp
                use_opp = True

        root_encs = [enc, opp_enc] if (use_opp and opp_enc is not None) else [enc]
        root_batch = stack_gen8_encoded(root_encs, self.device)
        tok8_all, glob8_all, pair_all = augment_gen8_batch(
            root_batch["tok"], root_batch["coords"], root_batch["ftgt"], root_batch["glob"],
            root_batch["tok_mask"], root_batch["planet_mask"], root_batch["raw_ships"],
            root_batch["raw_x"], root_batch["raw_y"], root_batch["raw_p_rad"],
            root_batch["raw_p_ships"], root_batch["raw_p_own_sign"],
            root_batch["map_diag"], root_batch["fleet_speed"],
            fp16_surplus_cmp=self.use_v2_norm,
        )
        h_cls_all, h_ent_all = net.encode(tok8_all, pair_all, glob8_all, root_batch["tok_mask"])

        batch = {k: (v[:1] if isinstance(v, torch.Tensor) else v) for k, v in root_batch.items()}
        tok8 = tok8_all[:1]
        h_cls = h_cls_all[:1]
        h_ent = h_ent_all[:1]
        v_root = float(net.decode_value_only(h_cls, h_ent, batch["tok_mask"])[0].item())
        self.last_value = max(-1.0, min(1.0, v_root))

        ar_subs, _, gate0_l, tgt0_l = self._decode_ar_suborders(
            enc, h_cls, h_ent, tok8, batch, k_max=k_max, model=net
        )
        ar_orders = _decode_suborders_to_orders(sim, enc, ar_subs) if ar_subs else []

        if self.conf_skip_prob < 1.0:
            p_act0 = float(torch.sigmoid(gate0_l[0]).item())
            if not ar_orders and (1.0 - p_act0) >= self.conf_skip_prob:
                return [], None
            if ar_orders and match_t >= self.opening_swap_t and p_act0 >= self.conf_skip_prob:
                top1_tp = float(F.softmax(tgt0_l[0], dim=-1).max().item())
                if (p_act0 * top1_tp) >= self.conf_skip_prob:
                    return ar_orders, None

        act0_lp = float(F.logsigmoid(gate0_l[0]).item())
        hold_lp = float(F.logsigmoid(-gate0_l[0]).item())
        tgt0_logp = F.log_softmax(tgt0_l[0].float(), dim=-1)
        ar_tgt0 = int(ar_subs[0][0]) if ar_subs else -1
        ar_tgt0_lp = float(tgt0_logp[ar_tgt0].item()) if ar_tgt0 >= 0 else float(tgt0_logp.max().item())

        cands_by_key: Dict[Tuple[Tuple[int, int, int, int], ...], Tuple[List[Order], float]] = {}

        def _add(ords: List[Order], rel_lp: float) -> None:
            key = _orders_canonical_key(ords)
            rc = max(-1.5, min(0.0, float(rel_lp)))
            prev = cands_by_key.get(key)
            if prev is None or rc > prev[1]:
                cands_by_key[key] = (ords, rc)

        def _add_synthetic(ords: List[Order], rel_lp: float) -> None:
            if self.use_v2_norm:
                subs = _orders_to_suborders(enc, ords)
                if _decode_suborders_to_orders(sim, enc, subs) != ords:
                    return
            _add(ords, rel_lp)

        ar_key = _orders_canonical_key(ar_orders)
        _add(ar_orders, 0.0)
        _add([], 0.0 if not ar_orders else min(0.0, hold_lp - act0_lp))

        top_k_n = min(self.top_k, p_cnt)
        top_t_indices = torch.topk(tgt0_l[0, :p_cnt], k=top_k_n).indices.tolist()
        alt_list: List[Tuple[List[Order], float]] = []
        for t_idx in top_t_indices:
            if not enc.legal_targets[int(t_idx)]:
                continue
            s_alt, _, _, _ = self._decode_ar_suborders(
                enc, h_cls, h_ent, tok8, batch, k_max=k_max, force_first_target=int(t_idx), model=net
            )
            o_alt = _decode_suborders_to_orders(sim, enc, s_alt)
            if o_alt:
                if ar_orders:
                    rel_t = float(tgt0_logp[int(t_idx)].item()) - ar_tgt0_lp
                else:
                    rel_t = (act0_lp - hold_lp) + (float(tgt0_logp[int(t_idx)].item()) - ar_tgt0_lp)
                rel_t = min(-0.05, rel_t)
                _add(o_alt, rel_t)
                alt_list.append((o_alt, rel_t))

        if len(alt_list) >= 2:
            comp = _combine_disjoint_orders(alt_list[0][0], alt_list[1][0])
            if len(comp) > len(alt_list[0][0]):
                _add_synthetic(comp, max(alt_list[0][1], alt_list[1][1]) - 0.12)

        t0_split = _make_tick0_split_candidate(sim, player)
        if t0_split:
            _add_synthetic(t0_split, -0.20)

        if self.enable_v3_redirect_cands:
            if any(isinstance(o, RedirOrder) for o in ar_orders):
                _add([o for o in ar_orders if not isinstance(o, RedirOrder)], -0.08)
            c_tact = _make_tactical_redirect_candidate(sim, player, ar_orders, enc, tok8, int(batch["max_p"]))
            if c_tact:
                _add_synthetic(c_tact, -0.10)

        pinned_keys = [ar_key]
        hold_key = _orders_canonical_key([])
        if hold_key != ar_key and hold_key in cands_by_key:
            pinned_keys.append(hold_key)
        ordered: List[Tuple[List[Order], float]] = [cands_by_key[k] for k in pinned_keys]
        rest = sorted((v for k, v in cands_by_key.items() if k not in pinned_keys), key=lambda kv: -kv[1])
        ordered.extend(rest[: max(0, self.max_candidates - len(ordered))])
        if len(ordered) <= 1:
            return ar_orders, None

        opp_orders: List[Order] = []
        opp_gate0_l: Optional[torch.Tensor] = None
        opp_tgt0_l: Optional[torch.Tensor] = None
        opp_h_cls: Optional[torch.Tensor] = None
        opp_h_ent: Optional[torch.Tensor] = None
        opp_tok8: Optional[torch.Tensor] = None
        opp_batch: Optional[Dict[str, Any]] = None
        if use_opp and opp_enc is not None:
            opp_batch = {k: (v[1:2] if isinstance(v, torch.Tensor) else v) for k, v in root_batch.items()}
            opp_h_cls = h_cls_all[1:2]
            opp_h_ent = h_ent_all[1:2]
            opp_tok8 = tok8_all[1:2]
            opp_subs, _, opp_gate0_l, opp_tgt0_l = self._decode_ar_suborders(
                opp_enc, opp_h_cls, opp_h_ent, opp_tok8, opp_batch, k_max=k_max, model=net
            )
            if opp_subs:
                opp_orders = _decode_suborders_to_orders(sim, opp_enc, opp_subs)

        return None, {
            "match_t": match_t, "enc": enc, "mx": mx, "my": my, "net": net, "k_max": k_max,
            "ar_orders": ar_orders, "ar_subs": ar_subs, "ordered": ordered, "opp_orders": opp_orders,
            "use_opp": use_opp, "opp_enc": opp_enc, "opp_player": opp_player,
            "gate0_l": gate0_l, "opp_gate0_l": opp_gate0_l, "opp_tgt0_l": opp_tgt0_l,
            "opp_h_cls": opp_h_cls, "opp_h_ent": opp_h_ent, "opp_tok8": opp_tok8, "opp_batch": opp_batch,
        }

    @torch.inference_mode()
    def act(self, sim: GalconSim, player: int) -> List[Order]:
        early, ctx = self._search_root(sim, player)
        if ctx is None:
            return early if early is not None else []

        match_t = float(ctx["match_t"])
        mx, my = bool(ctx["mx"]), bool(ctx["my"])
        ar_orders: List[Order] = ctx["ar_orders"]
        ordered: List[Tuple[List[Order], float]] = ctx["ordered"]
        opp_orders: List[Order] = ctx["opp_orders"]
        opp_player = int(ctx["opp_player"])
        horizon = self.rollout_horizon_open if match_t < self.opening_swap_t else self.rollout_horizon_mid
        vw = self.val_weight_open if match_t < GEN8_OPENING_SWAP_T else self.val_weight

        sims_1: List[Tuple[int, GalconSim]] = []
        for ci, (ords, _) in enumerate(ordered):
            wsim = sim.clone()
            wsim.step({player: ords, opp_player: opp_orders})
            for _ in range(max(0, horizon - 1)):
                if wsim.done or wsim.tick >= wsim.max_ticks:
                    break
                wsim.step({})
            sims_1.append((ci, wsim))

        val_by_ci = self._eval_leaves_batch(sims_1, player, mx, my, vw)
        s_by_ci = {ci: val_by_ci[ci] + self.prior_weight * ordered[ci][1] for ci in range(len(ordered))}
        scored = sorted(((sc, ci) for ci, sc in s_by_ci.items()), key=lambda x: -x[0])
        best_sc, best_ci = scored[0]
        if best_ci == 0 or (best_sc - s_by_ci[0]) < self.override_margin_1ply:
            self.last_value = max(-1.0, min(1.0, float(val_by_ci[0])))
            return ar_orders

        if self.enable_2ply_tiebreak and match_t >= 2.0:
            pair_cis = [0, best_ci]
            v2_by_ci: Dict[int, float] = {}
            live_wsims: Dict[int, GalconSim] = {}
            ply2_encs: List[EncodedGen8State] = []
            ply2_meta: List[Tuple[int, int, GalconSim, EncodedGen8State]] = []

            for ci in pair_cis:
                wsim = sim.clone()
                wsim.step({player: ordered[ci][0], opp_player: opp_orders})
                for _ in range(max(0, self.ply2_step - 1)):
                    if wsim.done or wsim.tick >= wsim.max_ticks:
                        break
                    wsim.step({})
                if wsim.done:
                    w = int(wsim.winner())
                    v2_by_ci[ci] = 2.0 if w == player else (0.0 if w == 0 else -2.0)
                    continue
                live_wsims[ci] = wsim
                enc_s = extract_gen8_state(
                    wsim, player, mirror_x=mx, mirror_y=my, glob11_max_fleets=self._glob11_max_fleets()
                )
                if len(enc_s.planet_ids) > 0 and np.any(enc_s.legal_targets) and (
                    any(p.owner == player for p in wsim.planets.values())
                    or any(fl.owner == player for fl in wsim.fleets.values())
                ):
                    ply2_encs.append(enc_s)
                    ply2_meta.append((ci, player, wsim, enc_s))
                if self.enable_opp_reply and (
                    any(p.owner == opp_player for p in wsim.planets.values())
                    or any(fl.owner == opp_player for fl in wsim.fleets.values())
                ):
                    omx2, omy2 = self._get_mirror(wsim, opp_player)
                    enc_o = extract_gen8_state(
                        wsim, opp_player, mirror_x=omx2, mirror_y=omy2, glob11_max_fleets=self._glob11_max_fleets()
                    )
                    if len(enc_o.planet_ids) > 0 and np.any(enc_o.legal_targets):
                        ply2_encs.append(enc_o)
                        ply2_meta.append((ci, opp_player, wsim, enc_o))

            orders_2: Dict[Tuple[int, int], List[Order]] = {}
            if ply2_encs:
                net2 = self.active_model(ply2_meta[0][2])
                p2b = stack_gen8_encoded(ply2_encs, self.device)
                t8_2, g8_2, pr_2 = augment_gen8_batch(
                    p2b["tok"], p2b["coords"], p2b["ftgt"], p2b["glob"],
                    p2b["tok_mask"], p2b["planet_mask"], p2b["raw_ships"],
                    p2b["raw_x"], p2b["raw_y"], p2b["raw_p_rad"],
                    p2b["raw_p_ships"], p2b["raw_p_own_sign"],
                    p2b["map_diag"], p2b["fleet_speed"],
                    fp16_surplus_cmp=self.use_v2_norm,
                )
                hc2, he2 = net2.encode(t8_2, pr_2, g8_2, p2b["tok_mask"])
                for idx_m, (ci, pl, ws, e2) in enumerate(ply2_meta):
                    t2 = float(ws.tick) * float(ws.tick_dt)
                    k2 = self.opening_k_max if t2 < self.opening_swap_t else self.midgame_k_max
                    sub_b = {k: (v[idx_m : idx_m + 1] if isinstance(v, torch.Tensor) else v) for k, v in p2b.items()}
                    subs2, _, _, _ = self._decode_ar_suborders(
                        e2, hc2[idx_m : idx_m + 1], he2[idx_m : idx_m + 1], t8_2[idx_m : idx_m + 1],
                        sub_b, k_max=k2, model=net2,
                    )
                    orders_2[(ci, pl)] = _decode_suborders_to_orders(ws, e2, subs2) if subs2 else []

            sims_2: List[Tuple[int, GalconSim]] = []
            vw2 = vw
            for ci, ws in live_wsims.items():
                t2 = float(ws.tick) * float(ws.tick_dt)
                vw2 = self.val_weight_open if t2 < GEN8_OPENING_SWAP_T else self.val_weight
                ws2 = ws.clone()
                ws2.step({player: orders_2.get((ci, player), []), opp_player: orders_2.get((ci, opp_player), [])})
                for _ in range(max(0, self.ply2_horizon - 1)):
                    if ws2.done or ws2.tick >= ws2.max_ticks:
                        break
                    ws2.step({})
                sims_2.append((ci, ws2))
            if sims_2:
                v2_by_ci.update(self._eval_leaves_batch(sims_2, player, mx, my, vw2))

            s2_ar = v2_by_ci.get(0, val_by_ci[0])
            s2_ch = v2_by_ci.get(best_ci, val_by_ci[best_ci]) + self.prior_weight * ordered[best_ci][1]
            if (s2_ch - s2_ar) < self.override_margin_2ply:
                self.last_value = max(-1.0, min(1.0, float(s2_ar)))
                return ar_orders
            self.last_value = max(-1.0, min(1.0, float(v2_by_ci.get(best_ci, val_by_ci[best_ci]))))
            return ordered[best_ci][0]

        self.last_value = max(-1.0, min(1.0, float(val_by_ci[best_ci])))
        return ordered[best_ci][0]


class _MCTSNode:
    __slots__ = (
        "sim", "depth", "t", "terminal", "value",
        "my_acts", "my_P", "my_N", "my_W", "my_pend",
        "op_acts", "op_P", "op_N", "op_W", "op_pend",
        "N", "children",
    )

    def __init__(self, sim: Optional[GalconSim], depth: int, t: float) -> None:
        self.sim: Optional[GalconSim] = sim
        self.depth = depth
        self.t = t
        self.terminal = False
        self.value = 0.0
        self.my_acts: List[List[Order]] = []
        self.op_acts: List[List[Order]] = []
        self.my_P = np.zeros(0)
        self.op_P = np.zeros(0)
        self.my_N = np.zeros(0)
        self.my_W = np.zeros(0)
        self.my_pend = np.zeros(0)
        self.op_N = np.zeros(0)
        self.op_W = np.zeros(0)
        self.op_pend = np.zeros(0)
        self.N = 0
        self.children: Dict[Tuple[int, int], "_MCTSNode"] = {}

    def set_actions(self, my_acts: List[List[Order]], my_P: np.ndarray, op_acts: List[List[Order]], op_P: np.ndarray) -> None:
        self.my_acts, self.op_acts = my_acts, op_acts
        self.my_P = np.asarray(my_P, dtype=np.float64)
        self.op_P = np.asarray(op_P, dtype=np.float64)
        a, b = len(my_acts), len(op_acts)
        self.my_N, self.my_W, self.my_pend = np.zeros(a), np.zeros(a), np.zeros(a)
        self.op_N, self.op_W, self.op_pend = np.zeros(b), np.zeros(b), np.zeros(b)

    @property
    def expandable(self) -> bool:
        return not self.terminal and len(self.my_acts) > 0


class Gen8MCTSV4Agent(Gen8SearchV3Agent):
    """Search v4: board-size-aware batched PUCT over Gen 8 macro actions (Search v3 fallback >20p)."""

    def __init__(
        self,
        *,
        sims: int = 24,
        c_puct: float = 1.25,
        leaf_batch: int = 8,
        max_depth: Optional[int] = 3,
        step_ticks: Optional[int] = None,
        opp_mode: str = "argmax",
        override_margin: float = 0.03,
        early_stop_margin: float = 0.30,
        decided_value: float = 0.92,
        virtual_loss: float = 0.5,
        prior_temp: float = 1.0,
        interior_hold: bool = False,
        v3_above_planets: int = 20,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.sims = max(1, int(sims))
        self.c_puct = float(c_puct)
        self.leaf_batch = max(1, int(leaf_batch))
        self.max_depth: Optional[int] = None if (max_depth is None or int(max_depth) <= 0) else int(max_depth)
        self.step_ticks = None if step_ticks is None else max(1, int(step_ticks))
        self.opp_mode = str(opp_mode)
        self.override_margin = float(override_margin)
        self.early_stop_margin = float(early_stop_margin)
        self.decided_value = float(decided_value)
        self.virtual_loss = float(virtual_loss)
        self.prior_temp = max(1e-3, float(prior_temp))
        self.interior_hold = bool(interior_hold)
        self.v3_above_planets = int(v3_above_planets)

    def _new_child(self, parent: _MCTSNode, a: int, b: int, player: int, step: int, dt_step: float) -> _MCTSNode:
        opp = 2 if player == 1 else 1
        ws = parent.sim.clone()
        ws.step({player: parent.my_acts[a], opp: parent.op_acts[b]})
        for _ in range(max(0, step - 1)):
            if ws.done or ws.tick >= ws.max_ticks:
                break
            ws.step({})
        child = _MCTSNode(ws, parent.depth + 1, parent.t + dt_step)
        parent.children[(a, b)] = child
        return child

    def _expand_leaves(
        self,
        leaves: List[_MCTSNode],
        player: int,
        mirrors: Tuple[Tuple[bool, bool], Tuple[bool, bool]],
        net: GalconGen8Transformer,
    ) -> None:
        opp = 2 if player == 1 else 1
        live: List[_MCTSNode] = []
        for nd in leaves:
            if nd.sim is not None and nd.sim.done:
                w = int(nd.sim.winner())
                nd.terminal = True
                nd.value = 2.0 if w == player else (0.0 if w == 0 else -2.0)
                nd.sim = None
            else:
                live.append(nd)
        if not live:
            return
        L = len(live)
        encs: List[EncodedGen8State] = []
        for nd in live:
            encs.append(
                extract_gen8_state(nd.sim, player, mirror_x=mirrors[0][0], mirror_y=mirrors[0][1], glob11_max_fleets=GEN8_MAX_FLEETS)
            )
        for nd in live:
            encs.append(
                extract_gen8_state(nd.sim, opp, mirror_x=mirrors[1][0], mirror_y=mirrors[1][1], glob11_max_fleets=GEN8_MAX_FLEETS)
            )
        b = stack_gen8_encoded(encs, self.device)
        t8, g8, pr = augment_gen8_batch(
            b["tok"], b["coords"], b["ftgt"], b["glob"],
            b["tok_mask"], b["planet_mask"], b["raw_ships"],
            b["raw_x"], b["raw_y"], b["raw_p_rad"],
            b["raw_p_ships"], b["raw_p_own_sign"],
            b["map_diag"], b["fleet_speed"],
            fp16_surplus_cmp=self.use_v2_norm,
        )
        hc_all, he_all = net.encode(t8, pr, g8, b["tok_mask"])
        if net is self.main_model:
            v_my = self.main_model.decode_value_only(hc_all[:L], he_all[:L], b["tok_mask"][:L], wdl_temp=self.wdl_temp).cpu().numpy()
        else:
            hc_v, he_v = self.main_model.encode(t8[:L], pr[:L], g8[:L], b["tok_mask"][:L])
            v_my = self.main_model.decode_value_only(hc_v, he_v, b["tok_mask"][:L], wdl_temp=self.wdl_temp).cpu().numpy()

        for i, nd in enumerate(live):
            vw = self.val_weight_open if nd.t < GEN8_OPENING_SWAP_T else self.val_weight
            heur = eval_heuristic(nd.sim, player, self.heur_horizon)
            nd.value = vw * float(v_my[i]) + (1.0 - vw) * float(heur)
            if self.max_depth is not None and nd.depth >= self.max_depth:
                nd.sim = None
                continue

            t_cur = float(nd.sim.tick) * float(nd.sim.tick_dt)
            k_max = self.opening_k_max if t_cur < self.opening_swap_t else self.midgame_k_max

            def _dec_row(row_idx: int) -> Tuple[List[Order], float]:
                e_r = encs[row_idx]
                if not e_r.planet_ids or not np.any(e_r.legal_targets):
                    return [], 0.0
                sub_b = {k: (v[row_idx : row_idx + 1] if isinstance(v, torch.Tensor) else v) for k, v in b.items()}
                subs, _, g_l, _ = self._decode_ar_suborders(
                    e_r, hc_all[row_idx : row_idx + 1], he_all[row_idx : row_idx + 1], t8[row_idx : row_idx + 1],
                    sub_b, k_max=k_max, model=net,
                )
                ords = _decode_suborders_to_orders(nd.sim, e_r, subs) if subs else []
                return ords, float(torch.sigmoid(g_l[0]).item())

            my_ar, my_g = _dec_row(i)
            if not my_ar or not self.interior_hold:
                my_acts, my_P = [my_ar], np.array([1.0], dtype=np.float64)
            else:
                my_acts, my_P = [my_ar, []], np.array([my_g, 1.0 - my_g], dtype=np.float64)

            op_ar, op_g = _dec_row(L + i)
            if self.opp_mode == "argmax" or not op_ar:
                op_acts, op_P = [op_ar], np.array([1.0], dtype=np.float64)
            else:
                op_acts, op_P = [op_ar, []], np.array([op_g, 1.0 - op_g], dtype=np.float64)
            nd.set_actions(my_acts, my_P, op_acts, op_P)

    def _select(self, node: _MCTSNode) -> Tuple[int, int]:
        sq = math.sqrt(max(1, node.N))
        n_eff = node.my_N + node.my_pend
        q = np.where(n_eff > 0, (node.my_W - self.virtual_loss * node.my_pend) / np.maximum(n_eff, 1.0), node.value)
        a = int(np.argmax(q + self.c_puct * node.my_P * sq / (1.0 + n_eff)))
        if len(node.op_acts) == 1:
            return a, 0
        o_eff = node.op_N + node.op_pend
        qo = np.where(o_eff > 0, (-node.op_W - self.virtual_loss * node.op_pend) / np.maximum(o_eff, 1.0), -node.value)
        b = int(np.argmax(qo + self.c_puct * node.op_P * sq / (1.0 + o_eff)))
        return a, b

    @staticmethod
    def _mark(path: List[Tuple[_MCTSNode, int, int]], delta: int) -> None:
        for nd, a, b in path:
            nd.my_pend[a] += delta
            nd.op_pend[b] += delta

    @staticmethod
    def _backup(path: List[Tuple[_MCTSNode, int, int]], v: float) -> None:
        for nd, a, b in path:
            nd.N += 1
            nd.my_N[a] += 1.0
            nd.my_W[a] += v
            nd.op_N[b] += 1.0
            nd.op_W[b] += v

    def _should_stop(self, root: _MCTSNode) -> bool:
        vis = root.my_N > 0
        if int(vis.sum()) < 2:
            return False
        q = root.my_W[vis] / root.my_N[vis]
        if float(q.min()) > self.decided_value or float(q.max()) < -self.decided_value:
            return True
        top = np.sort(q)[::-1]
        return bool(top[0] - top[1] >= self.early_stop_margin)

    @torch.inference_mode()
    def act(self, sim: GalconSim, player: int) -> List[Order]:
        if self.v3_above_planets > 0 and len(sim.planets) > self.v3_above_planets:
            return Gen8SearchV3Agent.act(self, sim, player)
        early, ctx = self._search_root(sim, player)
        if ctx is None:
            return early if early is not None else []

        ordered: List[Tuple[List[Order], float]] = ctx["ordered"]
        ar_orders: List[Order] = ctx["ar_orders"]
        opp = 2 if player == 1 else 1
        step = self.step_ticks or board_step_ticks(sim.width, sim.height, sim.fleet_speed, sim.tick_dt)
        dt_step = float(step) * float(sim.tick_dt)
        mirrors = ((bool(ctx["mx"]), bool(ctx["my"])), self._get_mirror(sim, opp))

        my_acts = [o for o, _ in ordered]
        rel = np.asarray([lp for _, lp in ordered], dtype=np.float64) / self.prior_temp
        my_P = np.exp(rel - rel.max())
        my_P /= my_P.sum()

        op_ar = list(ctx["opp_orders"])
        if self.opp_mode == "decoupled" and op_ar:
            g = float(torch.sigmoid(ctx["opp_gate0_l"][0]).item()) if ctx.get("opp_gate0_l") is not None else 0.5
            op_acts, op_P = [op_ar, []], np.array([g, 1.0 - g], dtype=np.float64)
        else:
            op_acts, op_P = [op_ar], np.array([1.0], dtype=np.float64)

        root = _MCTSNode(sim.clone(), 0, float(ctx["match_t"]))
        root.set_actions(my_acts, my_P, op_acts, op_P)
        net: GalconGen8Transformer = ctx["net"]

        kids = [self._new_child(root, a, 0, player, step, dt_step) for a in range(len(my_acts))]
        self._expand_leaves(kids, player, mirrors, net)
        for a, kid in enumerate(kids):
            self._backup([(root, a, 0)], kid.value)
        done = len(my_acts)

        while done < self.sims and not self._should_stop(root):
            paths: List[List[Tuple[_MCTSNode, int, int]]] = []
            new_leaves: List[_MCTSNode] = []
            known: List[Tuple[List[Tuple[_MCTSNode, int, int]], float]] = []
            pending: set = set()
            for _ in range(min(self.leaf_batch, self.sims - done)):
                path: List[Tuple[_MCTSNode, int, int]] = []
                nd = root
                collided = False
                while True:
                    a, b = self._select(nd)
                    path.append((nd, a, b))
                    child = nd.children.get((a, b))
                    if child is None:
                        child = self._new_child(nd, a, b, player, step, dt_step)
                        new_leaves.append(child)
                        pending.add(id(child))
                        paths.append(path)
                        break
                    if id(child) in pending:
                        collided = True
                        break
                    if not child.expandable:
                        known.append((path, child.value))
                        break
                    nd = child
                if collided:
                    break
                self._mark(path, +1)
                done += 1
            if not new_leaves and not known:
                break
            self._expand_leaves(new_leaves, player, mirrors, net)
            for path, leaf in zip(paths, new_leaves):
                self._mark(path, -1)
                self._backup(path, leaf.value)
            for path, v in known:
                self._mark(path, -1)
                self._backup(path, v)

        q = np.where(root.my_N > 0, root.my_W / np.maximum(root.my_N, 1.0), -np.inf)
        best = int(np.lexsort((q, root.my_N))[-1])
        pick = best if (best != 0 and float(q[best] - q[0]) >= self.override_margin) else 0
        if np.isfinite(q[pick]):
            self.last_value = max(-1.0, min(1.0, float(q[pick])))
        return ordered[pick][0] if pick != 0 else ar_orders


class Gen8BeamSearchAgent(Gen8MCTSV4Agent):
    """Hydra Matched-Horizon Progressive 4-Ply Reactive Beam Search (AClaybrook/galcon@f76fa7f).

    Screens all root candidates with exact Search v3 1-ply, selects the top ``beam_k=4``
    candidates (always keeping slot 0 = raw AR policy), builds up to ``root_op_k=2``
    symmetric opponent counter-replies, rolls all active ``(cand, opp)`` beams through
    ``react_steps=(2, 2, 2, 2)`` reactive policy plies + a board-aware flight-resolution
    tail (``board_step_ticks(...) + 2``), prunes ``4 -> 2`` finalists after ply 2, and
    overrides AR when the best finalist exceeds ``override_margin=0.025``.
    """

    def __init__(
        self,
        *,
        beam_k: int = 4,
        react_steps: Tuple[int, ...] | str = (2, 2, 2, 2),
        tail_ticks: Optional[int] = None,
        prune_after: int = 2,
        prune_k: int = 2,
        root_op_k: int = 2,
        min_opp_branch_prob: float = 0.22,
        opp_worst_weight: float = 0.25,
        mid_weight: float = 0.25,
        override_margin: float = 0.025,
        early_stop_margin: float = 0.25,
        decided_value: float = 0.92,
        **kwargs: Any,
    ) -> None:
        kwargs.setdefault("v3_above_planets", 0)
        super().__init__(
            override_margin=override_margin,
            early_stop_margin=early_stop_margin,
            decided_value=decided_value,
            **kwargs,
        )
        self.beam_k = max(2, int(beam_k))
        if isinstance(react_steps, str):
            self.react_steps = tuple(max(1, int(x)) for x in react_steps.split("-") if x.strip())
        else:
            self.react_steps = tuple(max(1, int(x)) for x in react_steps)
        self.tail_ticks = None if tail_ticks is None else max(1, int(tail_ticks))
        self.prune_after = max(0, int(prune_after))
        self.prune_k = max(2, int(prune_k))
        self.root_op_k = max(1, int(root_op_k))
        self.min_opp_branch_prob = float(min_opp_branch_prob)
        self.opp_worst_weight = float(opp_worst_weight)
        self.mid_weight = float(mid_weight)
        self.last_stats: Dict[str, Any] = {}

    @staticmethod
    def _action_sig(enc: EncodedGen8State, orders: Sequence[Order], mp: int) -> Tuple[Any, ...]:
        """Canonical slot-level action signature matching upstream ``_Action.sig()``."""
        if not orders:
            return ()
        parts: List[Tuple[int, int, Tuple[int, ...]]] = []
        fc = min(GEN8_MAX_FLEETS, len(enc.fleet_ids))
        for ts, pb, sb in _orders_to_suborders(enc, list(orders), k_max=GEN8_MAX_SUBORDERS)[:GEN8_MAX_SUBORDERS]:
            if int(ts) < 0:
                continue
            lim = mp + fc
            srcs = tuple(int(s) for s in np.flatnonzero(sb[:lim]).tolist())
            if not srcs:
                continue
            has_planet = any(s < mp for s in srcs)
            parts.append((int(ts), int(pb) if has_planet else 9, srcs))
        return tuple(parts)

    def _build_root_opp_actions(
        self, sim: GalconSim, ctx: Dict[str, Any], mp: int
    ) -> Tuple[List[List[Order]], np.ndarray]:
        """Build 1 or more full multi-order opponent replies at root (matching upstream)."""
        opp_enc: Optional[EncodedGen8State] = ctx.get("opp_enc")
        if opp_enc is None or not ctx.get("use_opp", True):
            return [[]], np.ones(1, dtype=np.float64)

        opp_orders: List[Order] = list(ctx.get("opp_orders") or [])
        op_ar_sig = self._action_sig(opp_enc, opp_orders, mp)
        op_is_hold = len(op_ar_sig) == 0
        g_t = ctx.get("opp_gate0_l")
        g = float(torch.sigmoid(g_t[0]).item()) if g_t is not None else (0.75 if not op_is_hold else 0.25)

        if self.root_op_k <= 1 and self.opp_mode == "argmax":
            return [opp_orders], np.ones(1, dtype=np.float64)

        raw_acts: List[List[Order]] = []
        raw_sigs: List[Tuple[Any, ...]] = []
        raw_w: List[float] = []
        opp_tgt0_l: Optional[torch.Tensor] = ctx.get("opp_tgt0_l")
        tgt_p = F.softmax(opp_tgt0_l[0].float(), dim=-1).cpu().numpy() if opp_tgt0_l is not None else None

        if not op_is_hold:
            first_t = int(op_ar_sig[0][0])
            p0 = float(tgt_p[first_t]) if (tgt_p is not None and first_t >= 0) else 1.0
            raw_acts.append(opp_orders)
            raw_sigs.append(op_ar_sig)
            raw_w.append(max(1e-6, g * p0))
        else:
            first_t = -1
            raw_acts.append([])
            raw_sigs.append(())
            raw_w.append(max(1e-6, 1.0 - g))

        if self.root_op_k > 1 and tgt_p is not None and ctx.get("opp_h_cls") is not None:
            leg = np.flatnonzero(opp_enc.legal_targets)
            if leg.size > 0:
                order = leg[np.argsort(-tgt_p[leg])]
                net = ctx["net"]
                k_max = int(ctx["k_max"])
                added = 0
                need_alts = self.root_op_k - (0 if op_is_hold else 1)
                for t_idx in order:
                    if added >= need_alts:
                        break
                    ti = int(t_idx)
                    if ti == first_t:
                        continue
                    pt = float(tgt_p[ti])
                    if pt < self.min_opp_branch_prob:
                        break
                    s_alt, _, _, _ = self._decode_ar_suborders(
                        opp_enc,
                        ctx["opp_h_cls"],
                        ctx["opp_h_ent"],
                        ctx["opp_tok8"],
                        ctx["opp_batch"],
                        k_max=k_max,
                        force_first_target=ti,
                        model=net,
                    )
                    o_alt = _decode_suborders_to_orders(sim, opp_enc, s_alt)
                    if o_alt:
                        raw_acts.append(o_alt)
                        raw_sigs.append(self._action_sig(opp_enc, o_alt, mp))
                        raw_w.append(max(1e-6, g * pt))
                        added += 1

        # Deduplicate by canonical action signature, summing probabilities
        by_sig: Dict[Tuple[Any, ...], int] = {}
        out_acts: List[List[Order]] = []
        out_w: List[float] = []
        for act, sig, w in zip(raw_acts, raw_sigs, raw_w):
            idx = by_sig.get(sig)
            w_f = max(1e-6, float(w))
            if idx is None:
                by_sig[sig] = len(out_acts)
                out_acts.append(act)
                out_w.append(w_f)
            else:
                out_w[idx] += w_f
        arr = np.asarray(out_w, dtype=np.float64)
        if self.prior_temp != 1.0:
            lp = np.log(np.maximum(arr, 1e-12)) / self.prior_temp
            arr = np.exp(lp - lp.max())
        s = float(arr.sum())
        arr = (arr / s) if s > 0.0 else np.full(len(out_acts), 1.0 / max(1, len(out_acts)), dtype=np.float64)
        return out_acts, arr

    def _rollout_step_policy(
        self,
        sims: List[GalconSim],
        ts: List[float],
        player: int,
        mirrors: Tuple[Tuple[bool, bool], Tuple[bool, bool]],
        net: GalconGen8Transformer,
        need_actions: bool,
    ) -> Tuple[List[float], List[List[Order]], List[List[Order]]]:
        """Score our value and (optionally) decode greedy multi-order policy for both seats in ONE encode."""
        B = len(sims)
        if B == 0:
            return [], [], []
        opp = 2 if player == 1 else 1
        g11_mf = self._glob11_max_fleets()

        if not need_actions:
            encs = [
                extract_gen8_state(ws, player, mirror_x=mirrors[0][0], mirror_y=mirrors[0][1], glob11_max_fleets=g11_mf)
                for ws in sims
            ]
            b = stack_gen8_encoded(encs, self.device)
            t8, g8, pr = augment_gen8_batch(
                b["tok"], b["coords"], b["ftgt"], b["glob"],
                b["tok_mask"], b["planet_mask"], b["raw_ships"],
                b["raw_x"], b["raw_y"], b["raw_p_rad"],
                b["raw_p_ships"], b["raw_p_own_sign"],
                b["map_diag"], b["fleet_speed"],
                fp16_surplus_cmp=self.use_v2_norm,
            )
            h_cls, h_ent = self.main_model.encode(t8, pr, g8, b["tok_mask"])
            v_my = self.main_model.decode_value_only(
                h_cls, h_ent, b["tok_mask"], wdl_temp=self.wdl_temp
            ).float().cpu().numpy()
            vals = [
                (self.val_weight_open if ts[i] < GEN8_OPENING_SWAP_T else self.val_weight) * float(v_my[i])
                + (1.0 - (self.val_weight_open if ts[i] < GEN8_OPENING_SWAP_T else self.val_weight))
                * float(eval_heuristic(sims[i], player, self.heur_horizon))
                for i in range(B)
            ]
            return vals, [], []

        encs = [
            extract_gen8_state(ws, player, mirror_x=mirrors[0][0], mirror_y=mirrors[0][1], glob11_max_fleets=g11_mf)
            for ws in sims
        ] + [
            extract_gen8_state(ws, opp, mirror_x=mirrors[1][0], mirror_y=mirrors[1][1], glob11_max_fleets=g11_mf)
            for ws in sims
        ]
        b = stack_gen8_encoded(encs, self.device)
        t8, g8, pr = augment_gen8_batch(
            b["tok"], b["coords"], b["ftgt"], b["glob"],
            b["tok_mask"], b["planet_mask"], b["raw_ships"],
            b["raw_x"], b["raw_y"], b["raw_p_rad"],
            b["raw_p_ships"], b["raw_p_own_sign"],
            b["map_diag"], b["fleet_speed"],
            fp16_surplus_cmp=self.use_v2_norm,
        )
        h_cls, h_ent = net.encode(t8, pr, g8, b["tok_mask"])
        if net is self.main_model:
            v_my = self.main_model.decode_value_only(
                h_cls[:B], h_ent[:B], b["tok_mask"][:B], wdl_temp=self.wdl_temp
            ).float().cpu().numpy()
        else:
            hc_v, he_v = self.main_model.encode(t8[:B], pr[:B], g8[:B], b["tok_mask"][:B])
            v_my = self.main_model.decode_value_only(
                hc_v, he_v, b["tok_mask"][:B], wdl_temp=self.wdl_temp
            ).float().cpu().numpy()

        vals = [
            (self.val_weight_open if ts[i] < GEN8_OPENING_SWAP_T else self.val_weight) * float(v_my[i])
            + (1.0 - (self.val_weight_open if ts[i] < GEN8_OPENING_SWAP_T else self.val_weight))
            * float(eval_heuristic(sims[i], player, self.heur_horizon))
            for i in range(B)
        ]

        my_acts: List[List[Order]] = []
        op_acts: List[List[Order]] = []
        for i in range(B):
            k_max = self.opening_k_max if ts[i] < self.opening_swap_t else self.midgame_k_max
            for row_idx, out_list in ((i, my_acts), (B + i, op_acts)):
                e_r = encs[row_idx]
                if not e_r.planet_ids or not np.any(e_r.legal_targets):
                    out_list.append([])
                    continue
                sub_b = {k: (v[row_idx : row_idx + 1] if isinstance(v, torch.Tensor) else v) for k, v in b.items()}
                subs, _, _, _ = self._decode_ar_suborders(
                    e_r, h_cls[row_idx : row_idx + 1], h_ent[row_idx : row_idx + 1], t8[row_idx : row_idx + 1],
                    sub_b, k_max=k_max, model=net,
                )
                out_list.append(_decode_suborders_to_orders(sims[i], e_r, subs) if subs else [])
        return vals, my_acts, op_acts

    @torch.inference_mode()
    def act(self, sim: GalconSim, player: int) -> List[Order]:
        early, ctx = self._search_root(sim, player)
        if ctx is None:
            return early if early is not None else []

        match_t = float(ctx["match_t"])
        enc: EncodedGen8State = ctx["enc"]
        mx, my = bool(ctx["mx"]), bool(ctx["my"])
        ar_orders: List[Order] = ctx["ar_orders"]
        ordered: List[Tuple[List[Order], float]] = ctx["ordered"]
        opp_orders: List[Order] = ctx["opp_orders"]
        opp = 2 if player == 1 else 1
        mp = max(1, len(enc.planet_ids))
        net: GalconGen8Transformer = ctx["net"]

        # Stage 1: exact Search v3 1-ply screen over all root candidates
        horizon1 = self.rollout_horizon_open if match_t < self.opening_swap_t else self.rollout_horizon_mid
        vw1 = self.val_weight_open if match_t < GEN8_OPENING_SWAP_T else self.val_weight
        sims_1: List[Tuple[int, GalconSim]] = []
        for ci, (ords, _) in enumerate(ordered):
            wsim = sim.clone()
            wsim.step({player: ords, opp: opp_orders})
            for _ in range(max(0, horizon1 - 1)):
                if wsim.done or wsim.tick >= wsim.max_ticks:
                    break
                wsim.step({})
            sims_1.append((ci, wsim))
        v1_by_ci = self._eval_leaves_batch(sims_1, player, mx, my, vw1)
        s1_by_ci = {ci: v1_by_ci[ci] + self.prior_weight * ordered[ci][1] for ci in range(len(ordered))}
        ranked = sorted(range(len(ordered)), key=lambda ci: -s1_by_ci[ci])
        v1_vals = [v1_by_ci[ci] for ci in range(len(ordered))]
        if min(v1_vals) > self.decided_value or max(v1_vals) < -self.decided_value:
            self.last_stats = {"mode": "beam", "stage2": False, "pick": 0}
            return ar_orders
        if ranked[0] == 0 and len(ranked) >= 2 and (s1_by_ci[0] - s1_by_ci[ranked[1]]) >= self.early_stop_margin:
            self.last_stats = {"mode": "beam", "stage2": False, "pick": 0}
            return ar_orders

        # Select top-K beam candidates (always retaining slot 0 = ar_orders)
        beam_cis: List[int] = [0]
        for ci in ranked:
            if ci not in beam_cis:
                beam_cis.append(ci)
            if len(beam_cis) >= self.beam_k:
                break

        # Build symmetric opponent root replies (1 or 2 when uncertain)
        op_acts, op_P = self._build_root_opp_actions(sim, ctx, mp)
        op_acts = op_acts[: self.root_op_k]
        op_P = op_P[: len(op_acts)]
        op_P = op_P / max(1e-12, float(op_P.sum()))

        mirrors = ((mx, my), self._get_mirror(sim, opp))
        tail = self.tail_ticks or (board_step_ticks(sim.width, sim.height, sim.fleet_speed, sim.tick_dt) + 2)
        schedule = list(self.react_steps) + [tail]
        dt = float(sim.tick_dt)

        # Stage 2: matched-horizon progressive 4-ply reactive rollout
        K, O = len(beam_cis), len(op_acts)
        B = K * O
        sims_beam = [sim.clone() for _ in range(B)]
        cur_my: List[List[Order]] = [list(ordered[beam_cis[ci_idx]][0]) for ci_idx in range(K) for _ in range(O)]
        cur_op: List[List[Order]] = [list(op_acts[b_idx]) for _ in range(K) for b_idx in range(O)]
        cur_t = [match_t] * B
        done_flags = [False] * B
        active_cands = list(range(K))
        term_vals = [0.0] * B
        traj_vals: List[List[float]] = [[] for _ in range(B)]

        def _cand_agg(ci_idx: int) -> float:
            opp_vs: List[float] = []
            for b_idx in range(O):
                tr = traj_vals[ci_idx * O + b_idx]
                v_fin = tr[-1]
                if len(tr) > 1 and self.mid_weight > 0.0:
                    v_mid = float(sum(tr[:-1]) / len(tr[:-1]))
                    v_path = (1.0 - self.mid_weight) * v_fin + self.mid_weight * v_mid
                else:
                    v_path = v_fin
                opp_vs.append(v_path)
            if O == 1:
                v_cand = opp_vs[0]
            else:
                v_exp = float(sum(float(op_P[b]) * opp_vs[b] for b in range(O)))
                v_min = float(min(opp_vs))
                v_cand = (1.0 - self.opp_worst_weight) * v_exp + self.opp_worst_weight * v_min
            return v_cand + self.prior_weight * ordered[beam_cis[ci_idx]][1]

        for s_idx, step in enumerate(schedule):
            is_last = s_idx == len(schedule) - 1
            active_beams = [ci_idx * O + b_idx for ci_idx in active_cands for b_idx in range(O)]
            for i in active_beams:
                if done_flags[i]:
                    continue
                ws = sims_beam[i]
                ws.step({player: cur_my[i], opp: cur_op[i]})
                for _ in range(max(0, step - 1)):
                    if ws.done or ws.tick >= ws.max_ticks:
                        break
                    ws.step({})
                cur_t[i] += step * dt
                if ws.done:
                    done_flags[i] = True
                    win = int(ws.winner())
                    term_vals[i] = 2.0 if win == player else (0.0 if win == 0 else -2.0)

            eval_idxs = [i for i in active_beams if not done_flags[i]]
            if eval_idxs:
                vals, next_my, next_op = self._rollout_step_policy(
                    [sims_beam[i] for i in eval_idxs],
                    [cur_t[i] for i in eval_idxs],
                    player,
                    mirrors,
                    net,
                    need_actions=not is_last,
                )
                for j, i in enumerate(eval_idxs):
                    traj_vals[i].append(vals[j])
                    if not is_last:
                        cur_my[i] = next_my[j]
                        cur_op[i] = next_op[j]
            for i in active_beams:
                if done_flags[i]:
                    traj_vals[i].append(term_vals[i])

            if (
                not is_last
                and self.prune_after > 0
                and (s_idx + 1) == self.prune_after
                and len(active_cands) > self.prune_k
            ):
                ranked_c = sorted(active_cands, key=lambda c_i: -_cand_agg(c_i))
                kept = [0]
                for c_i in ranked_c:
                    if c_i not in kept:
                        kept.append(c_i)
                    if len(kept) >= self.prune_k:
                        break
                active_cands = kept

        scores_map = {c_i: _cand_agg(c_i) for c_i in active_cands}
        best_c = max(active_cands, key=lambda c_i: scores_map[c_i])
        pick_ci = 0
        pick_c = 0
        if best_c != 0 and (scores_map[best_c] - scores_map[0]) >= self.override_margin:
            pick_ci = beam_cis[best_c]
            pick_c = best_c
        if pick_c in scores_map and math.isfinite(scores_map[pick_c]):
            self.last_value = max(-1.0, min(1.0, float(scores_map[pick_c])))
        self.last_stats = {
            "mode": "beam",
            "stage2": True,
            "beam_k": K,
            "finalists": len(active_cands),
            "root_op_acts": O,
            "horizon_ticks": sum(schedule),
            "pick": pick_ci,
            "scores": [scores_map.get(i, float("-inf")) for i in range(K)],
        }
        return ordered[pick_ci][0] if pick_ci != 0 else ar_orders
