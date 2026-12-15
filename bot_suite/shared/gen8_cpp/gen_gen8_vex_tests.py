#!/usr/bin/env python3
"""Generate PyTorch -> pure-VEX parity tests for AClaybrook Gen 8.5 (pure, search) and Gen 8.6 (pure, search, mcts).

Zero dependency on external AClaybrook/galcon checkouts — uses static frozen galcon_bot_arena bots.
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path
from typing import List

import torch

from galcon_bot_arena.bots import make_bot
from galcon_bot_arena.bots.aclaybrook.extract import augment_gen8_batch, extract_gen8_state, stack_gen8_encoded
from galcon_bot_arena.sim import GalconSim, SendOrder, generate_galcon_map


def _fmt_f(arr) -> str:
    return ",".join(f"{float(x):.7g}" for x in arr)


def _fmt_i(arr) -> str:
    return ",".join(str(int(x)) for x in arr)


def _capture_pure_snapshot(sim: GalconSim, py_bot, player: int, label: str, mid_k: int) -> str:
    mx, my = py_bot._agent._get_mirror(sim, player)
    use_v2 = bool(getattr(py_bot._agent, "use_v2_norm", False))
    glob11_mf = py_bot._agent._glob11_max_fleets() if hasattr(py_bot._agent, "_glob11_max_fleets") else None
    enc = extract_gen8_state(sim, player, mirror_x=mx, mirror_y=my, glob11_max_fleets=glob11_mf)
    batch = stack_gen8_encoded([enc], py_bot._agent.device)
    t8, g8, pf = augment_gen8_batch(
        batch["tok"], batch["coords"], batch["ftgt"], batch["glob"],
        batch["tok_mask"], batch["planet_mask"], batch["raw_ships"],
        batch["raw_x"], batch["raw_y"], batch["raw_p_rad"], batch["raw_p_ships"],
        batch["raw_p_own_sign"], batch["map_diag"], batch["fleet_speed"],
        fp16_surplus_cmp=use_v2,
    )
    with torch.inference_mode():
        hc, he = py_bot._agent.main_model.encode(t8, pf, g8, batch["tok_mask"])
        val_py = float(py_bot._agent.main_model.decode_value_only(hc, he, batch["tok_mask"]).item())
        k_max = 3 if float(sim.tick) * float(sim.tick_dt) < 10.0 else mid_k
        _, _, gl_py, tl_py = py_bot._agent._decode_ar_suborders(enc, hc, he, t8, batch, k_max=k_max)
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


def _capture_search_snapshot(
    sim_cur: GalconSim, py_bot, player: int, label: str, strict_orders: bool, init_pkg: str, fn_name: str
) -> str:
    mx, my = py_bot._agent._get_mirror(sim_cur, player)
    opp_p = 2 if player == 1 else 1
    omx, omy = py_bot._agent._get_mirror(sim_cur, opp_p)
    orders = py_bot.act(sim_cur, player)
    pl_s = sorted(sim_cur.planets.values(), key=lambda p: p.id)
    fl_s = sorted(sim_cur.fleets.values(), key=lambda f: f.id)
    wk = [1 if isinstance(o, SendOrder) else 2 for o in orders]
    ws = [o.src_id if isinstance(o, SendOrder) else o.fleet_id for o in orders]
    wd = [o.dst_id for o in orders]
    wp = [o.percent if isinstance(o, SendOrder) else 0 for o in orders]
    ls = [
        f"func test_{label}() {{",
        f"\tfor !{init_pkg}.Init(50000) {{",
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
        f"\tords := {fn_name}(pId, pOw, pSh, pX, pY, pPr, pRd, fId, fOw, fSh, fX, fY, fTg, fRd, {sim_cur.width:.7g}, {sim_cur.height:.7g}, {sim_cur.fleet_speed:.7g}, {sim_cur.tick}, {sim_cur.tick_dt:.7g}, {sim_cur.max_ticks}, {player}, true, {'true' if mx else 'false'}, {'true' if my else 'false'}, {'true' if omx else 'false'}, {'true' if omy else 'false'})",
        "\tdt := millis() - t0",
        f'\tprintln("{fn_name} {label}: gotOrders=", len(ords), "wantOrders=", len(wantKind), "ms=", dt)',
    ]
    if strict_orders:
        ls.extend(
            [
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
            ]
        )
    else:
        ls.extend(
            [
                "\tfor i := 0; i < len(ords); i++ {",
                "\t\tif ords[i].Kind == 1 && (ords[i].Percent < 5 || ords[i].Percent > 100) {",
                '\t\t\tpanic("illegal percent")',
                "\t\t}",
                "\t}",
            ]
        )
    ls.append("}")
    return "\n".join(ls)


def _gen_family(
    repo: Path,
    *,
    gen_label: str,
    pure_bot_name: str,
    search_bot_name: str,
    mcts_bot_name: str | None,
    beam_bot_name: str | None = None,
    pure_pkg: str,
    search_pkg: str,
    mcts_pkg: str | None,
    beam_pkg: str | None = None,
    pure_out: Path,
    search_out: Path,
    mcts_out: Path | None,
    beam_out: Path | None = None,
    mid_k: int,
) -> None:
    planets = generate_galcon_map(seed=42, num_planets=20, width=542.0, height=361.0, symmetric=True, neutral_ships_max=35)

    # 1. Pure tests
    py_bot = make_bot(pure_bot_name)
    opp = make_bot("waffle")
    sim = GalconSim(copy.deepcopy(planets), [], width=542.0, height=361.0, max_ticks=240, allow_redirect=True)
    py_bot.reset()
    tests: List[str] = [
        f"package {pure_pkg}",
        "",
        f"// Auto-generated PyTorch -> pure-VEX parity tests for AClaybrook {gen_label} Pure.",
        "",
    ]
    tests.append(_capture_pure_snapshot(sim, py_bot, 1, "tick0_p1", mid_k))
    tests.append("")
    tests.append(_capture_pure_snapshot(sim, py_bot, 2, "tick0_p2_mirrored", mid_k))
    tests.append("")
    for _ in range(4):
        sim.step({1: py_bot.act(sim, 1), 2: opp.act(sim, 2)})
    tests.append(_capture_pure_snapshot(sim, py_bot, 1, "tick4_opening_fleets", mid_k))
    tests.append("")
    for _ in range(10):
        sim.step({1: py_bot.act(sim, 1), 2: opp.act(sim, 2)})
    tests.append(_capture_pure_snapshot(sim, py_bot, 1, "tick14_mid_fleets", mid_k))
    tests.append("")
    pure_out.write_text("\n".join(tests), encoding="utf-8")
    print(f"Wrote {pure_out}")

    # 2. Search v3 tests
    py_search = make_bot(search_bot_name)
    opp2 = make_bot("waffle")
    sim_s = GalconSim(copy.deepcopy(planets), [], width=542.0, height=361.0, max_ticks=240, allow_redirect=True)
    py_search.reset()
    stests: List[str] = [
        f"package {search_pkg}",
        "",
        f'import "{pure_pkg}"',
        "",
        f"// Auto-generated Python -> pure-VEX parity tests for AClaybrook {gen_label} Search v3.",
        "",
    ]
    stests.append(_capture_search_snapshot(sim_s, py_search, 1, "tick0_delegate_pure", True, pure_pkg, "ActSearch"))
    stests.append("")
    for _ in range(10):
        sim_s.step({1: py_search.act(sim_s, 1), 2: opp2.act(sim_s, 2)})
    stests.append(_capture_search_snapshot(sim_s, py_search, 1, "tick10_opening_lookahead", False, pure_pkg, "ActSearch"))
    stests.append("")
    for _ in range(6):
        sim_s.step({1: py_search.act(sim_s, 1), 2: opp2.act(sim_s, 2)})
    stests.append(_capture_search_snapshot(sim_s, py_search, 1, "tick16_mid_lookahead", False, pure_pkg, "ActSearch"))
    stests.append("")
    search_out.write_text("\n".join(stests), encoding="utf-8")
    print(f"Wrote {search_out}")

    # 3. Search v4 MCTS tests (Gen 8.6)
    if mcts_bot_name and mcts_pkg and mcts_out:
        py_mcts = make_bot(mcts_bot_name)
        opp3 = make_bot("waffle")
        sim_m = GalconSim(copy.deepcopy(planets), [], width=542.0, height=361.0, max_ticks=240, allow_redirect=True)
        py_mcts.reset()
        mtests: List[str] = [
            f"package {mcts_pkg}",
            "",
            f'import "{pure_pkg}"',
            "",
            f"// Auto-generated Python -> pure-VEX parity tests for AClaybrook {gen_label} Search v4 MCTS.",
            "",
        ]
        mtests.append(_capture_search_snapshot(sim_m, py_mcts, 1, "tick0_delegate_pure", True, pure_pkg, "ActMCTS"))
        mtests.append("")
        for _ in range(10):
            sim_m.step({1: py_mcts.act(sim_m, 1), 2: opp3.act(sim_m, 2)})
        mtests.append(_capture_search_snapshot(sim_m, py_mcts, 1, "tick10_mcts_20p", False, pure_pkg, "ActMCTS"))
        mtests.append("")
        # Also test >20p fallback to Search v3 on 26p
        pl26 = generate_galcon_map(seed=43, num_planets=26, width=618.0, height=412.0, symmetric=True, neutral_ships_max=45)
        sim_26 = GalconSim(copy.deepcopy(pl26), [], width=618.0, height=412.0, max_ticks=240, allow_redirect=True)
        py_mcts.reset()
        for _ in range(10):
            sim_26.step({1: py_mcts.act(sim_26, 1), 2: opp3.act(sim_26, 2)})
        mtests.append(_capture_search_snapshot(sim_26, py_mcts, 1, "tick10_26p_v3_fallback", False, pure_pkg, "ActMCTS"))
        mtests.append("")
        mcts_out.write_text("\n".join(mtests), encoding="utf-8")
        print(f"Wrote {mcts_out}")

    # 4. Progressive 4-Ply Reactive Beam Search tests (Hydra Beam)
    if beam_bot_name and beam_pkg and beam_out:
        py_beam = make_bot(beam_bot_name)
        opp4 = make_bot("waffle")
        sim_b = GalconSim(copy.deepcopy(planets), [], width=542.0, height=361.0, max_ticks=240, allow_redirect=True)
        py_beam.reset()
        btests: List[str] = [
            f"package {beam_pkg}",
            "",
            f'import "{pure_pkg}"',
            "",
            f"// Auto-generated Python -> pure-VEX parity tests for AClaybrook {gen_label} Beam Search.",
            "",
        ]
        btests.append(_capture_search_snapshot(sim_b, py_beam, 1, "tick0_delegate_pure", True, pure_pkg, "ActBeam"))
        btests.append("")
        for _ in range(10):
            sim_b.step({1: py_beam.act(sim_b, 1), 2: opp4.act(sim_b, 2)})
        btests.append(_capture_search_snapshot(sim_b, py_beam, 1, "tick10_beam_20p", False, pure_pkg, "ActBeam"))
        btests.append("")
        # Native beam search on 26p (no v3 fallback!)
        pl26 = generate_galcon_map(seed=43, num_planets=26, width=618.0, height=412.0, symmetric=True, neutral_ships_max=45)
        sim_26b = GalconSim(copy.deepcopy(pl26), [], width=618.0, height=412.0, max_ticks=240, allow_redirect=True)
        py_beam.reset()
        for _ in range(10):
            sim_26b.step({1: py_beam.act(sim_26b, 1), 2: opp4.act(sim_26b, 2)})
        btests.append(_capture_search_snapshot(sim_26b, py_beam, 1, "tick10_beam_26p", False, pure_pkg, "ActBeam"))
        btests.append("")
        beam_out.write_text("\n".join(btests), encoding="utf-8")
        print(f"Wrote {beam_out}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate PyTorch -> pure-VEX parity tests for AClaybrook Gen 8 families")
    ap.add_argument(
        "--only",
        type=str,
        default="",
        help="Comma-separated pure_pkg filter (e.g. gen87dsoup3). Empty generates all.",
    )
    args = ap.parse_args()
    only = {s.strip() for s in args.only.split(",") if s.strip()} if args.only else set()

    repo = Path(__file__).resolve().parents[3]
    families = [
        dict(
            gen_label="Gen 8.5 Lean v3",
            pure_bot_name="gen8_5_pure",
            search_bot_name="gen8_5_search",
            mcts_bot_name=None,
            pure_pkg="gen8",
            search_pkg="gen8search",
            mcts_pkg=None,
            pure_out=repo / "bot_suite" / "aclaybrook_gen8_5_lean_v3_pure" / "vex" / "gen8_test.vex",
            search_out=repo / "bot_suite" / "aclaybrook_gen8_5_lean_v3_search_v3_clean" / "vex" / "gen8search_test.vex",
            mcts_out=None,
            mid_k=2,
        ),
        dict(
            gen_label="Gen 8.6",
            pure_bot_name="gen8_6_pure",
            search_bot_name="gen8_6_search",
            mcts_bot_name="gen8_6_mcts",
            pure_pkg="gen86",
            search_pkg="gen86search",
            mcts_pkg="gen86mcts",
            pure_out=repo / "bot_suite" / "aclaybrook_gen8_6_pure" / "vex" / "gen86_test.vex",
            search_out=repo / "bot_suite" / "aclaybrook_gen8_6_search_v3" / "vex" / "gen86search_test.vex",
            mcts_out=repo / "bot_suite" / "aclaybrook_gen8_6_mcts_v4" / "vex" / "gen86mcts_test.vex",
            mid_k=3,
        ),
        dict(
            gen_label="Gen 8.6 Soup4",
            pure_bot_name="gen8_6_soup4_pure",
            search_bot_name="gen8_6_soup4_search",
            mcts_bot_name="gen8_6_soup4_mcts",
            pure_pkg="gen86soup4",
            search_pkg="gen86soup4search",
            mcts_pkg="gen86soup4mcts",
            pure_out=repo / "bot_suite" / "aclaybrook_gen8_6_soup4_pure" / "vex" / "gen86soup4_test.vex",
            search_out=repo / "bot_suite" / "aclaybrook_gen8_6_soup4_search_v3" / "vex" / "gen86soup4search_test.vex",
            mcts_out=repo / "bot_suite" / "aclaybrook_gen8_6_soup4_mcts_v4" / "vex" / "gen86soup4mcts_test.vex",
            mid_k=3,
        ),
        dict(
            gen_label="Gen 8.7d Soup3 (Hydra)",
            pure_bot_name="gen8_7d_soup3_pure",
            search_bot_name="gen8_7d_soup3_search",
            mcts_bot_name="gen8_7d_soup3_mcts",
            beam_bot_name="gen8_7d_soup3_beam",
            pure_pkg="gen87dsoup3",
            search_pkg="gen87dsoup3search",
            mcts_pkg="gen87dsoup3mcts",
            beam_pkg="gen87dsoup3beam",
            pure_out=repo / "bot_suite" / "aclaybrook_gen8_7d_soup3_pure" / "vex" / "gen87dsoup3_test.vex",
            search_out=repo / "bot_suite" / "aclaybrook_gen8_7d_soup3_search_v3" / "vex" / "gen87dsoup3search_test.vex",
            mcts_out=repo / "bot_suite" / "aclaybrook_gen8_7d_soup3_mcts_v4" / "vex" / "gen87dsoup3mcts_test.vex",
            beam_out=repo / "bot_suite" / "aclaybrook_gen8_7d_soup3_beam" / "vex" / "gen87dsoup3beam_test.vex",
            mid_k=3,
        ),
    ]
    for fam in families:
        if only and fam["pure_pkg"] not in only:
            continue
        _gen_family(repo, **fam)


if __name__ == "__main__":
    main()
