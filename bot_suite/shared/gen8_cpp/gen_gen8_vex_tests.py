#!/usr/bin/env python3
"""Generate PyTorch -> pure-VEX parity tests (`gen8_test.vex` and `gen8search_test.vex`)
for AClaybrook Gen 8.5 Lean v3 Pure & Search v3_clean."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch

from galcon_bot_arena.bots import make_bot
from galcon_bot_arena.bots.aclaybrook import _arena_sim_to_aclaybrook
from galcon_bot_arena.sim import GalconSim, RedirOrder, SendOrder, generate_galcon_map
from galcon.gen8_model import _enc7_to_batch_tensors, _extract_gen8_cpp_one, augment_gen8_batch


def _fmt_f(arr) -> str:
    return ",".join(f"{float(x):.7g}" for x in arr)


def _fmt_i(arr) -> str:
    return ",".join(str(int(x)) for x in arr)


def _capture_snapshot(sim: GalconSim, py_bot, player: int, label: str) -> str:
    ac = _arena_sim_to_aclaybrook(sim)
    mx, my = py_bot._agent._get_mirror(ac, player)
    enc = _extract_gen8_cpp_one(ac, player, mx, my)
    batch = _enc7_to_batch_tensors([enc], py_bot._agent.device)
    t8, g8, pf = augment_gen8_batch(
        batch["tok"], batch["coords"], batch["ftgt"], batch["glob"],
        batch["tok_mask"], batch["planet_mask"], batch["raw_ships"],
        batch["raw_x"], batch["raw_y"], batch["raw_p_rad"], batch["raw_p_ships"],
        batch["raw_p_own_sign"], batch["map_diag"], batch["fleet_speed"],
    )
    with torch.inference_mode():
        hc, he = py_bot._agent.main_model.encode(t8, pf, g8, batch["tok_mask"])
        val_py = float(py_bot._agent.main_model.decode_value_only(hc, he, batch["tok_mask"]).item())
        k_max = 3 if float(sim.tick) * float(sim.tick_dt) < 10.0 else 2
        subs, _, gl_py, tl_py = py_bot._agent._decode_ar_suborders(enc, hc, he, t8, batch, k_max=k_max)
        gate_py = float(gl_py[0].item())
        tgt_py = tl_py[0].cpu().numpy()
    orders = py_bot.act(sim, player)

    pl = sorted(sim.planets.values(), key=lambda p: p.id)
    fl = sorted(sim.fleets.values(), key=lambda f: f.id)

    want_kinds = [1 if isinstance(o, SendOrder) else 2 for o in orders]
    want_srcs = [o.src_id if isinstance(o, SendOrder) else o.fleet_id for o in orders]
    want_dsts = [o.dst_id for o in orders]
    want_pcts = [o.percent if isinstance(o, SendOrder) else 0 for o in orders]

    lines = [
        f"func testParity_{label}() {{",
        "\tfor !Init(50000) {",
        "\t}",
        f"\tpId := []int{{{_fmt_i([p.id for p in pl])}}}",
        f"\tpOw := []int{{{_fmt_i([p.owner for p in pl])}}}",
        f"\tpSh := []float{{{_fmt_f([p.ships for p in pl])}}}",
        f"\tpX := []float{{{_fmt_f([p.x for p in pl])}}}",
        f"\tpY := []float{{{_fmt_f([p.y for p in pl])}}}",
        f"\tpPr := []float{{{_fmt_f([p.production for p in pl])}}}",
        f"\tpRd := []float{{{_fmt_f([p.radius for p in pl])}}}",
        f"\tfId := []int{{{_fmt_i([f.id for f in fl])}}}",
        f"\tfOw := []int{{{_fmt_i([f.owner for f in fl])}}}",
        f"\tfSh := []float{{{_fmt_f([f.ships for f in fl])}}}",
        f"\tfX := []float{{{_fmt_f([f.x for f in fl])}}}",
        f"\tfY := []float{{{_fmt_f([f.y for f in fl])}}}",
        f"\tfTg := []int{{{_fmt_i([f.target for f in fl])}}}",
        f"\tfRd := []float{{{_fmt_f([f.radius for f in fl])}}}",
        f"\twantTgt := []float{{{_fmt_f(tgt_py)}}}",
        f"\twantKind := []int{{{_fmt_i(want_kinds)}}}",
        f"\twantSrc := []int{{{_fmt_i(want_srcs)}}}",
        f"\twantDst := []int{{{_fmt_i(want_dsts)}}}",
        f"\twantPct := []int{{{_fmt_i(want_pcts)}}}",
        "\tt0 := millis()",
        f"\tords, val, gate, tgt := ActPure(pId, pOw, pSh, pX, pY, pPr, pRd, fId, fOw, fSh, fX, fY, fTg, fRd, {sim.width:.7g}, {sim.height:.7g}, {sim.fleet_speed:.7g}, {sim.tick}, {sim.tick_dt:.7g}, {sim.max_ticks}, {player}, true, {'true' if mx else 'false'}, {'true' if my else 'false'})",
        "\tdt := millis() - t0",
        f"\tvDiff := abs(val - ({val_py:.7g}))",
        f"\tgDiff := abs(gate - ({gate_py:.7g}))",
        "\tmaxTDiff := 0.0",
        "\tfor i := 0; i < len(wantTgt); i++ {",
        "\t\tif wantTgt[i] > -1e8 {",
        "\t\t\td := abs(tgt[i] - wantTgt[i])",
        "\t\t\tif d > maxTDiff { maxTDiff = d }",
        "\t\t}",
        "\t}",
        f'\tprintln("parity {label}: orders=", len(ords), "valDiff=", vDiff, "gateDiff=", gDiff, "maxTgtDiff=", maxTDiff, "ms=", dt)',
        "\tif vDiff > 0.05 {",
        '\t\tpanic("valDiff too large: " + str(vDiff))',
        "\t}",
        "\tif gDiff > 0.25 {",
        '\t\tpanic("gateDiff too large: " + str(gDiff))',
        "\t}",
        "\tif maxTDiff > 0.35 {",
        '\t\tpanic("maxTgtDiff too large: " + str(maxTDiff))',
        "\t}",
        "\tif len(ords) != len(wantKind) {",
        '\t\tpanic("order count mismatch: got " + str(len(ords)) + " want " + str(len(wantKind)))',
        "\t}",
        "\tfor i := 0; i < len(wantKind); i++ {",
        "\t\tif ords[i].Kind != wantKind[i] || ords[i].SrcId != wantSrc[i] || ords[i].DstId != wantDst[i] || ords[i].Percent != wantPct[i] {",
        '\t\t\tpanic("order mismatch at " + str(i))',
        "\t\t}",
        "\t}",
        "}",
    ]
    return "\n".join(lines)


def main() -> None:
    repo = Path(__file__).resolve().parents[3]
    py_bot = make_bot("aclaybrook_gen8_5_lean_v3_pure")
    opp = make_bot("waffle")

    planets = generate_galcon_map(seed=42, num_planets=20, width=542.0, height=361.0, symmetric=True, neutral_ships_max=35)
    sim = GalconSim(copy.deepcopy(planets), [], width=542.0, height=361.0, max_ticks=240, allow_redirect=True)
    py_bot.reset()

    tests: List[str] = [
        "package gen8",
        "",
        "// Auto-generated PyTorch -> pure-VEX parity tests for AClaybrook Gen 8.5 Lean v3 Pure.",
        "",
    ]

    # Snapshot 1: tick 0 (P1, no fleets)
    tests.append(_capture_snapshot(sim, py_bot, 1, "tick0_p1"))
    tests.append("")
    # Snapshot 2: tick 0 (P2 mirrored, no fleets)
    tests.append(_capture_snapshot(sim, py_bot, 2, "tick0_p2_mirrored"))
    tests.append("")

    for _ in range(4):
        sim.step({1: py_bot.act(sim, 1), 2: opp.act(sim, 2)})
    # Snapshot 3: tick 4 (opening with fleets)
    tests.append(_capture_snapshot(sim, py_bot, 1, "tick4_opening_fleets"))
    tests.append("")

    for _ in range(10):
        sim.step({1: py_bot.act(sim, 1), 2: opp.act(sim, 2)})
    # Snapshot 4: tick 14 (mid-opening contested fleets)
    tests.append(_capture_snapshot(sim, py_bot, 1, "tick14_mid_fleets"))
    tests.append("")

    out_path = repo / "bot_suite" / "aclaybrook_gen8_5_lean_v3_pure" / "vex" / "gen8_test.vex"
    out_path.write_text("\n".join(tests), encoding="utf-8")
    print(f"Wrote {out_path}")

    # Generate Search v3_clean VEX tests
    py_search = make_bot("aclaybrook_gen8_5_lean_v3_search_v3_clean")
    opp2 = make_bot("waffle")
    sim_s = GalconSim(copy.deepcopy(planets), [], width=542.0, height=361.0, max_ticks=240, allow_redirect=True)
    py_search.reset()

    stests: List[str] = [
        "package gen8search",
        "",
        'import "gen8"',
        "",
        "// Auto-generated Python -> pure-VEX parity tests for AClaybrook Gen 8.5 Lean v3 Search v3_clean.",
        "",
    ]

    def _cap_search(sim_cur: GalconSim, player: int, label: str, strict_orders: bool) -> str:
        ac = _arena_sim_to_aclaybrook(sim_cur)
        mx, my = py_search._agent._get_mirror(ac, player)
        opp_p = 2 if player == 1 else 1
        omx, omy = py_search._agent._get_mirror(ac, opp_p)
        orders = py_search.act(sim_cur, player)
        pl_s = sorted(sim_cur.planets.values(), key=lambda p: p.id)
        fl_s = sorted(sim_cur.fleets.values(), key=lambda f: f.id)
        wk = [1 if isinstance(o, SendOrder) else 2 for o in orders]
        ws = [o.src_id if isinstance(o, SendOrder) else o.fleet_id for o in orders]
        wd = [o.dst_id for o in orders]
        wp = [o.percent if isinstance(o, SendOrder) else 0 for o in orders]
        ls = [
            f"func testSearch_{label}() {{",
            "\tfor !gen8.Init(50000) {",
            "\t}",
            f"\tpId := []int{{{_fmt_i([p.id for p in pl_s])}}}",
            f"\tpOw := []int{{{_fmt_i([p.owner for p in pl_s])}}}",
            f"\tpSh := []float{{{_fmt_f([p.ships for p in pl_s])}}}",
            f"\tpX := []float{{{_fmt_f([p.x for p in pl_s])}}}",
            f"\tpY := []float{{{_fmt_f([p.y for p in pl_s])}}}",
            f"\tpPr := []float{{{_fmt_f([p.production for p in pl_s])}}}",
            f"\tpRd := []float{{{_fmt_f([p.radius for p in pl_s])}}}",
            f"\tfId := []int{{{_fmt_i([f.id for f in fl_s])}}}",
            f"\tfOw := []int{{{_fmt_i([f.owner for f in fl_s])}}}",
            f"\tfSh := []float{{{_fmt_f([f.ships for f in fl_s])}}}",
            f"\tfX := []float{{{_fmt_f([f.x for f in fl_s])}}}",
            f"\tfY := []float{{{_fmt_f([f.y for f in fl_s])}}}",
            f"\tfTg := []int{{{_fmt_i([f.target for f in fl_s])}}}",
            f"\tfRd := []float{{{_fmt_f([f.radius for f in fl_s])}}}",
            f"\twantKind := []int{{{_fmt_i(wk)}}}",
            "\tt0 := millis()",
            f"\tords := ActSearch(pId, pOw, pSh, pX, pY, pPr, pRd, fId, fOw, fSh, fX, fY, fTg, fRd, {sim_cur.width:.7g}, {sim_cur.height:.7g}, {sim_cur.fleet_speed:.7g}, {sim_cur.tick}, {sim_cur.tick_dt:.7g}, {sim_cur.max_ticks}, {player}, true, {'true' if mx else 'false'}, {'true' if my else 'false'}, {'true' if omx else 'false'}, {'true' if omy else 'false'})",
            "\tdt := millis() - t0",
            f'\tprintln("search {label}: gotOrders=", len(ords), "wantOrders=", len(wantKind), "ms=", dt)',
        ]
        if strict_orders:
            ls.extend([
                f"\twantSrc := []int{{{_fmt_i(ws)}}}",
                f"\twantDst := []int{{{_fmt_i(wd)}}}",
                f"\twantPct := []int{{{_fmt_i(wp)}}}",
                "\tif len(ords) != len(wantKind) {",
                '\t\tpanic("order count mismatch: got " + str(len(ords)) + " want " + str(len(wantKind)))',
                "\t}",
                "\tfor i := 0; i < len(wantKind); i++ {",
                "\t\tif ords[i].Kind != wantKind[i] || ords[i].SrcId != wantSrc[i] || ords[i].DstId != wantDst[i] || ords[i].Percent != wantPct[i] {",
                '\t\t\tpanic("order mismatch at " + str(i))',
                "\t\t}",
                "\t}",
            ])
        else:
            ls.extend([
                "\t// Verify all returned orders are valid legal orders for player",
                "\tfor i := 0; i < len(ords); i++ {",
                "\t\tif ords[i].Kind == 1 && (ords[i].Percent < 5 || ords[i].Percent > 100) {",
                '\t\t\tpanic("illegal percent")',
                "\t\t}",
                "\t}",
            ])
        ls.append("}")
        return "\n".join(ls)

    stests.append(_cap_search(sim_s, 1, "tick0_delegate_pure", True))
    stests.append("")
    for _ in range(10):
        sim_s.step({1: py_search.act(sim_s, 1), 2: opp2.act(sim_s, 2)})
    stests.append(_cap_search(sim_s, 1, "tick10_opening_lookahead", False))
    stests.append("")
    for _ in range(6):
        sim_s.step({1: py_search.act(sim_s, 1), 2: opp2.act(sim_s, 2)})
    stests.append(_cap_search(sim_s, 1, "tick16_mid_lookahead", False))
    stests.append("")

    out_s = repo / "bot_suite" / "aclaybrook_gen8_5_lean_v3_search_v3_clean" / "vex" / "gen8search_test.vex"
    out_s.write_text("\n".join(stests), encoding="utf-8")
    print(f"Wrote {out_s}")


if __name__ == "__main__":
    main()
