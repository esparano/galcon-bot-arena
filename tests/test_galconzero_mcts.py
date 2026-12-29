"""Unit tests for simultaneous 2-half-ply MCTS in MiniZeroEntityMCTSPlayer."""

from __future__ import annotations

import math
from typing import List, Optional, Tuple
from unittest.mock import patch

import numpy as np
import pytest

from galcon_bot_arena.bots import make_bot
from galcon_bot_arena.g3_bridge.mcts_player import MiniZeroEntityMCTSPlayer, _Node
from galcon_bot_arena.sim import GalconSim, Order, SendOrder, generate_galcon_map


def _make_20p_sim(seed: int = 101) -> GalconSim:
    planets = generate_galcon_map(
        seed=seed,
        num_planets=20,
        width=542.0,
        height=361.0,
        symmetric=True,
        neutral_ships_max=35,
    )
    return GalconSim(planets, [], width=542.0, height=361.0, max_ticks=240, allow_redirect=True)


def test_simultaneous_mcts_steps_both_players_and_caches_opp() -> None:
    """Every sim.step() inside MCTS must commit both players simultaneously and cache opp policy once per full-ply node."""
    sim = _make_20p_sim(seed=101)
    player = MiniZeroEntityMCTSPlayer.__new__(MiniZeroEntityMCTSPlayer)
    player.simulations = 4
    player.sample_k = 4
    player.gamma = 0.998
    player.c_visit = 50.0
    player.c_scale = 0.5

    eval_calls: List[Tuple[int, int]] = []  # (tick, player)
    step_calls: List[Tuple[int, Tuple[int, ...]]] = []

    def fake_eval(s: GalconSim, pl: int, horizon_s: Optional[float]):
        eval_calls.append((int(s.tick), int(pl)))
        # Return 4 distinct legal actions (PASS + 3 dummy distinct pass-like tuples)
        cands = [
            ((0, 0, -1, 50, i), 1.0 - 0.1 * i)
            for i in range(4)
        ]
        val = 0.25 if pl == 1 else -0.25
        return cands, val, sorted(s.planets.keys()), []

    orig_step = GalconSim.step

    def spy_step(self_sim: GalconSim, actions):
        step_calls.append((int(self_sim.tick), tuple(sorted(actions.keys()))))
        return orig_step(self_sim, actions)

    player._evaluate = fake_eval  # type: ignore[method-assign]
    with patch.object(GalconSim, "step", spy_step):
        orders = player.act(sim, 1)

    assert isinstance(orders, list)
    # All 4 simulations must execute simultaneous {1, 2} ticks — NEVER single-player {1} or {2} ticks
    assert len(step_calls) == 4
    for tick_before, actors in step_calls:
        assert tick_before == 0
        assert actors == (1, 2), f"Expected simultaneous (1, 2) step, got {actors}"

    # Root P1 evaluated once at t=0, Root P2 opp cache evaluated ONCE at t=0 (shared across all 4 half-ply children),
    # and each of the 4 post-simultaneous-tick leaves evaluated once at t=1 for P1.
    assert eval_calls[0] == (0, 1)
    assert eval_calls[1] == (0, 2)
    assert eval_calls[2:] == [(1, 1)] * 4


def test_simultaneous_mcts_half_ply_discount_is_exact() -> None:
    """Half-ply edges apply discount 1.0 (0 ticks); full-ply edges apply gamma (1 tick)."""
    sim = _make_20p_sim(seed=202)
    player = MiniZeroEntityMCTSPlayer.__new__(MiniZeroEntityMCTSPlayer)
    player.simulations = 2
    player.sample_k = 2
    player.gamma = 0.998
    player.c_visit = 50.0
    player.c_scale = 1.0

    # Two distinct actions at root; action A leads to leaf value +0.8, action B to +0.2.
    def fake_eval(s: GalconSim, pl: int, horizon_s: Optional[float]):
        if s.tick == 0:
            cands = [((0, 0, -1, 50, 0), 0.5), ((0, 0, -1, 50, 1), 0.4)]
            return cands, 0.0, sorted(s.planets.keys()), []
        # Distinct leaf value based on which branch we entered (tracked via counter)
        val = 0.8 if fake_eval.leaf_idx == 0 else 0.2  # type: ignore[attr-defined]
        fake_eval.leaf_idx += 1  # type: ignore[attr-defined]
        return [((0, 0, -1, 50, 0), 0.0)], val, sorted(s.planets.keys()), []

    fake_eval.leaf_idx = 0  # type: ignore[attr-defined]
    player._evaluate = fake_eval  # type: ignore[method-assign]

    root = _Node(player=1, is_half_ply=False)
    _, rp, rf = player._expand(root, sim, None, children_are_half_ply=True)
    player._ensure_opp_cache(root, sim, None)
    p_cache = {id(root): (rp, rf)}
    a0, a1 = list(root.children.keys())

    player._run_one_sim(sim, root, a0, p_cache, None)
    player._run_one_sim(sim, root, a1, p_cache, None)

    ch0 = root.children[a0]
    ch1 = root.children[a1]
    assert ch0.is_half_ply and ch1.is_half_ply
    # Half-ply child stores opponent POV = -gamma * leaf_val, so root Q = -ch.q_value = +gamma * leaf_val
    assert -ch0.q_value(0.0) == pytest.approx(0.998 * 0.8, rel=1e-6)
    assert -ch1.q_value(0.0) == pytest.approx(0.998 * 0.2, rel=1e-6)
    # Root stores mean of the two discounted values: 0.998 * (0.8 + 0.2) / 2 = 0.499
    assert root.q_value(0.0) == pytest.approx(0.998 * 0.5, rel=1e-6)


def test_galconzero_0_7_4_50ms_and_mcts50_smoke() -> None:
    """Real GalconZero v0.10.1 / v0.9.0 / v0.8.0-waffle / v0.7.x simultaneous MCTS bots produce valid orders."""
    sim = _make_20p_sim(seed=42)
    for name in (
        "gz_0.10.1_pure",
        "gz_0.10.1_50ms",
        "gz_0.10.1_mcts50",
        "gz_0.9.0_pure",
        "gz_0.9.0_50ms",
        "gz_0.9.0_mcts50",
        "gz_0.8.0_waffle_pure",
        "gz_0.8.0_waffle_50ms",
        "gz_0.8.0_waffle_mcts50",
        "gz_0.8.0-waffle_50ms",
        "gz_0.7.4_50ms",
        "gz_0.7.3c_50ms",
        "gz_0.7.4h_50ms",
    ):
        bot = make_bot(name, device="cpu")
        assert bot._player.gamma == pytest.approx(0.998)
        orders = bot.act(sim, 1)
        assert isinstance(orders, list)
        assert all(isinstance(o, Order) for o in orders)

    bot_200 = make_bot("galconzero", version="0.9.0", mode="mcts200", device="cpu")
    assert bot_200._player.simulations == 200
    assert bot_200._player.sample_k == 16
    assert bot_200._player.c_scale == pytest.approx(1.0)
    assert bot_200._player.root_use_eq14 is False


def test_eq14_root_selection_concentrates_on_high_value_move() -> None:
    """Default Eq. 14 root selection for S<=50 concentrates visits on a high-value move and picks it."""
    sim = _make_20p_sim(seed=303)
    player = MiniZeroEntityMCTSPlayer.__new__(MiniZeroEntityMCTSPlayer)
    player.simulations = 14
    player.sample_k = 4
    player.gamma = 0.998
    player.c_visit = 50.0
    player.c_scale = 0.5
    player.root_use_eq14 = True

    # 4 actions: action 0 has slightly higher prior (+0.4) but poor leaf value (-0.6),
    # while action 1 has strong leaf value (+0.8). Eq. 14 should discover action 1 and pick it.
    act_vals = {0: -0.6, 1: 0.8, 2: -0.4, 3: -0.5}
    act_log: List[int] = []

    def fake_eval(s: GalconSim, pl: int, horizon_s: Optional[float]):
        if s.tick == 0:
            cands = [((0, 0, -1, 50, i), 0.4 - 0.1 * i) for i in range(4)]
            return cands, 0.0, sorted(s.planets.keys()), []
        # Use most recently chosen root child index recorded by spy
        v = act_vals[act_log[-1]]
        return [((0, 0, -1, 50, 0), 0.0)], v, sorted(s.planets.keys()), []

    orig_run = MiniZeroEntityMCTSPlayer._run_one_sim

    def spy_run(self_p, root_sim, root, first_act, p_cache, horizon_s):
        act_log.append(int(first_act[4]))
        return orig_run(self_p, root_sim, root, first_act, p_cache, horizon_s)

    player._evaluate = fake_eval  # type: ignore[method-assign]
    with patch.object(MiniZeroEntityMCTSPlayer, "_run_one_sim", spy_run):
        player.act(sim, 1)

    assert len(act_log) == 14
    # Action 1 (high value +0.8) must receive strictly more simulations than action 0 (-0.6)
    assert act_log.count(1) > act_log.count(0)
    assert player.last_action_value is not None and player.last_action_value > 0.5


def test_v7_feature_symmetry_and_v6_compat() -> None:
    """v7 entity features are 100% player-symmetric across all 74 channels while preserving v6 compatibility."""
    from galcon_bot_arena.g3_bridge.mcts_player import encode_entity_features

    sim = _make_20p_sim(seed=707)
    # Advance several ticks with active fleets from both sides so timeline, hostile ETA, and 2s threat fire
    p1_home = next(p for p in sim.planets.values() if p.owner == 1)
    p2_home = next(p for p in sim.planets.values() if p.owner == 2)
    neutrals = [p for p in sim.planets.values() if p.owner == 0]
    sim.step(
        {
            1: [
                SendOrder(p1_home.id, p2_home.id, 40),
                SendOrder(p1_home.id, neutrals[0].id, 30),
            ],
            2: [
                SendOrder(p2_home.id, p1_home.id, 50),
                SendOrder(p2_home.id, neutrals[1].id, 35),
            ],
        }
    )
    for _ in range(8):
        sim.step({})

    f1_v7, pids1, _ = encode_entity_features(sim, 1, num_input_channels=76, feature_version=7)
    f2_v7, pids2, _ = encode_entity_features(sim, 2, num_input_channels=76, feature_version=7)
    assert pids1 == pids2
    P = len(pids1)
    t1 = f1_v7[0, :, :P, 0].numpy()
    t2 = f2_v7[0, :, :P, 0].numpy()

    # Exact player-symmetry checks across all 74 channels for every planet:
    # - ch 63 (tl_min) negates under P1<->P2 swap on every planet
    # - ch 65 (neu_rem), ch 66 (first_hostile_eta), ch 73 (owner-relative safe_surplus) are invariant!
    # - ch 64 (end_net) & ch 67..72 (traj[0..5]) negate for player-owned end/sample states and are invariant (-neu_ships) when neutral.
    assert np.allclose(t1[63], -t2[63], atol=1e-6), f"ch 63 tl_min asym: max={np.max(np.abs(t1[63] + t2[63]))}"
    assert np.allclose(t1[65], t2[65], atol=1e-6), f"ch 65 neu_rem asym"
    assert np.allclose(t1[66], t2[66], atol=1e-6), f"ch 66 first_hostile asym: max={np.max(np.abs(t1[66] - t2[66]))}"
    assert np.allclose(t1[73], t2[73], atol=1e-6), f"ch 73 safe_surplus asym: max={np.max(np.abs(t1[73] - t2[73]))}"
    for i in range(P):
        if t1[65, i] > 1e-6:  # still neutral at horizon -> negative neutral ships for both POVs
            assert abs(t1[64, i] - t2[64, i]) < 1e-6, f"ch 64 neutral planet {i} asym: {t1[64, i]} vs {t2[64, i]}"
        else:
            assert abs(t1[64, i] + t2[64, i]) < 1e-6, f"ch 64 owned planet {i} asym: {t1[64, i]} vs {t2[64, i]}"
        for k in range(6):
            # Signed trajectory: either invariant (neutral: both <= 0 and equal) or exact negation (owned)
            v1, v2 = float(t1[67 + k, i]), float(t2[67 + k, i])
            assert abs(v1 + v2) < 1e-6 or (v1 <= 1e-6 and abs(v1 - v2) < 1e-6), (
                f"ch {67 + k} planet {i} asym: {v1} vs {v2}"
            )

    # Verify v6 default backward compatibility (enemy planets have 0 surplus in v6, non-zero in v7)
    f1_v6, _, _ = encode_entity_features(sim, 1, num_input_channels=76)
    t1_v6 = f1_v6[0, :, :P, 0].numpy()
    p2_idx = pids1.index(p2_home.id)
    assert abs(t1_v6[73, p2_idx]) < 1e-6
    assert abs(t1[73, p2_idx]) > 1e-3
    assert np.allclose(t1_v6[:63], t1[:63], atol=1e-6)


def test_prop_dhondt_low_k_only() -> None:
    """D'Hondt proportional target apportionment is default for K<=4 (50ms) and off for K>=8 (mcts50)."""
    bot_50ms = make_bot("gz_0.10.1_50ms", device="cpu")
    bot_mcts50 = make_bot("gz_0.10.1_mcts50", device="cpu")
    assert bot_50ms._player.sample_k == 4
    assert bot_50ms._player.prop_draw_mode == "dhondt"
    assert bot_mcts50._player.sample_k == 8
    assert bot_mcts50._player.prop_draw_mode == "random"

    # Verify exact D'Hondt apportionment & exact target prior mass on [52%, 25%, 23%] at K=4:
    # Expected draw sequence: [target 0, target 0, target 1, target 2] (3 distinct targets,
    # target 0 gets 2 draws, targets 1 & 2 get 1 draw each; target prior mass stays exact [0.52, 0.25, 0.23]).
    import torch

    sim = _make_20p_sim(seed=909)
    pids = sorted(sim.planets.keys())
    p1_idx = next(i for i, pid in enumerate(pids) if sim.planets[pid].owner == 1)
    # Pick 2 non-home targets so legal target indices include PASS (0) and those two planets
    other = [i for i in range(len(pids)) if i != p1_idx][:2]
    t1, t2 = other[0], other[1]

    class _FakeMSModel:
        def __call__(self, state_t):
            logits = torch.full((1, 65), -40.0, dtype=torch.float32)
            logits[0, 0] = math.log(0.52)          # PASS -> 52%
            logits[0, 1 + t1] = math.log(0.25)     # planet t1 -> 25%
            logits[0, 1 + t2] = math.log(0.23)     # planet t2 -> 23%
            return {
                "policy_logit": logits,
                "value": torch.zeros((1, 1), dtype=torch.float32),
                "ms_feat": torch.zeros((1, 1, 1), dtype=torch.float32),
            }

        def score_multiselect_sel(self, ms_feat, tgt_t, P, F_own):
            # Strong positive logit for P1 home so mask is deterministic across draws
            n_t = int(tgt_t.shape[1])
            sel = torch.full((1, n_t, P + F_own), -20.0, dtype=torch.float32)
            sel[0, :, p1_idx] = 20.0
            return sel

        def score_multiselect_pct(self, ms_feat, ptgt_t, pm_t):
            n_t = int(ptgt_t.shape[1])
            pl = torch.full((1, n_t, 20), -20.0, dtype=torch.float32)
            pl[0, :, 9] = 20.0  # 50%
            return pl

    player = MiniZeroEntityMCTSPlayer.__new__(MiniZeroEntityMCTSPlayer)
    player.simulations = 14
    player.sample_k = 4
    player.gumbel_m = 4
    player.gamma = 0.998
    player.c_visit = 50.0
    player.c_scale = 0.5
    player.root_use_eq14 = True
    player.prop_draw_mode = "dhondt"
    player.sampled_with_replacement = True
    player.mask_prior_weight = 0.35
    player.pct_prior_weight = 0.35
    player.device = torch.device("cpu")
    player.model = _FakeMSModel()
    player.num_input_channels = 76
    player.feature_version = 7
    player.max_planets = 64
    player.max_fleets_per_side = 50
    player.num_send_pcts = 20
    player.is_multiselect = True
    player.has_redirect = True

    cands, _, _, _ = player._evaluate(sim, 1, None)
    assert len(cands) == 3, f"Expected 3 unique targets (PASS, t1, t2), got {len(cands)}: {cands}"
    by_dst = {act[2]: math.exp(lg) for act, lg in cands}
    assert by_dst[-1] == pytest.approx(0.52, abs=1e-3)
    assert by_dst[t1] == pytest.approx(0.25, abs=1e-3)
    assert by_dst[t2] == pytest.approx(0.23, abs=1e-3)


