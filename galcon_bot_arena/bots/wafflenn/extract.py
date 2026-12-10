"""Extract Waffle's quantized neural network weights from VEX mod files into a compact NPZ archive.

Reads ``nnw.vex`` (main net, e.g. ``reach6``) and optionally ``nnw2.vex`` (opening net, e.g. ``opl1``)
from Waffle's ``galcon_nn_mod/nn/`` folder and stores the exact lossless ``uint8`` packed weights,
per-4x4-block ``float32`` scales, biases, LayerNorm parameters, attention distance slopes, and
fleet-target relation biases in a single compressed ``.npz`` file.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


def _parse_vex_file(path: Path) -> Tuple[Dict[str, float], Dict[str, np.ndarray]]:
    text = path.read_text(encoding="utf-8")
    consts: Dict[str, float] = {}
    arrays: Dict[str, np.ndarray] = {}
    for m in re.finditer(r"const\s+(\w+)\s*=\s*([^\r\n/]+)", text):
        raw_val = m.group(2).strip()
        try:
            consts[m.group(1)] = float(raw_val)
        except ValueError:
            continue
    for m in re.finditer(r"var\s+(\w+)\s*=\s*\[\]float\{([^}]*)\}", text):
        name = m.group(1)
        body = m.group(2).strip()
        if not body:
            arrays[name] = np.empty(0, dtype=np.float64)
        else:
            arrays[name] = np.fromstring(body, sep=",", dtype=np.float64)
    return consts, arrays


def _unpack_wp_to_uint8(wp: np.ndarray, total_weights: int) -> np.ndarray:
    """Decode VEX ``WP`` (3 unsigned bytes packed into one 24-bit integer float) to flat ``uint8``."""
    packed = np.rint(wp).astype(np.int64)
    b0 = packed & 0xFF
    b1 = (packed >> 8) & 0xFF
    b2 = (packed >> 16) & 0xFF
    flat = np.empty(len(packed) * 3, dtype=np.uint8)
    flat[0::3] = b0.astype(np.uint8)
    flat[1::3] = b1.astype(np.uint8)
    flat[2::3] = b2.astype(np.uint8)
    return flat[:total_weights]


def extract_vex_weights(
    nnw_path: str | Path,
    nnw2_path: Optional[str | Path] = None,
    out_path: str | Path = Path(__file__).with_name("weights.npz"),
    *,
    variant_path: Optional[str | Path] = None,
    variant_suffix: str = "",
) -> Path:
    """Extract lossless weights from ``nnw.vex`` (+ optional ``nnw2.vex`` or variant ``nnwtun.vex``/``nnwns.vex``) to ``out_path``."""
    nnw_p = Path(nnw_path)
    c1, a1 = _parse_vex_file(nnw_p)

    wlt = np.rint(a1["WLT"]).astype(np.int32)
    wso = np.rint(a1["WSO"]).astype(np.int32)
    n_layers = len(wlt) // 4
    total_weights = 0
    for k in range(n_layers):
        nin = 4 * int(wlt[k * 4])
        nout = 4 * int(wlt[k * 4 + 1])
        total_weights += nin * nout

    if variant_path is not None:
        _, av = _parse_vex_file(Path(variant_path))
        sfx = variant_suffix
        wp_arr = av[f"WP{sfx}"]
        wsc_arr = av[f"WSC{sfx}"]
        wb_arr = av[f"WB{sfx}"]
        wln_arr = av[f"WLN{sfx}"]
        wslope_arr = av[f"WSLOPE{sfx}"]
        wrel_arr = av[f"WREL{sfx}"]
    else:
        wp_arr = a1["WP"]
        wsc_arr = a1["WSC"]
        wb_arr = a1["WB"]
        wln_arr = a1["WLN"]
        wslope_arr = a1["WSLOPE"]
        wrel_arr = a1["WREL"]

    payload: Dict[str, np.ndarray] = {
        "D": np.array(int(round(c1["D"])), dtype=np.int32),
        "HEADS": np.array(int(round(c1["HEADS"])), dtype=np.int32),
        "LAYERS": np.array(int(round(c1["LAYERS"])), dtype=np.int32),
        "TF": np.array(int(round(c1["TF"])), dtype=np.int32),
        "GF": np.array(int(round(c1.get("GF", 10.0))), dtype=np.int32),
        "G3R": np.array(int(round(c1.get("G3R", 0.0))), dtype=np.int32),
        "WLT": wlt,
        "WSO": wso,
        "q0": _unpack_wp_to_uint8(wp_arr, total_weights),
        "wsc0": wsc_arr.astype(np.float32),
        "wb0": wb_arr.astype(np.float32),
        "wln0": wln_arr.astype(np.float32),
        "wslope0": wslope_arr.astype(np.float32),
        "wrel0": wrel_arr.astype(np.float32),
    }

    nets = 1
    swapt = 0.0
    if nnw2_path is not None and Path(nnw2_path).is_file():
        c2, a2 = _parse_vex_file(Path(nnw2_path))
        nets = int(round(c2.get("NETS", 2.0)))
        swapt = float(c2.get("SWAPT", 10.0))
        if nets > 1 and "WP2" in a2 and len(a2["WP2"]) > 0:
            payload["q1"] = _unpack_wp_to_uint8(a2["WP2"], total_weights)
            payload["wsc1"] = a2["WSC2"].astype(np.float32)
            payload["wb1"] = a2["WB2"].astype(np.float32)
            payload["wln1"] = a2["WLN2"].astype(np.float32)
            payload["wslope1"] = a2["WSLOPE2"].astype(np.float32)
            payload["wrel1"] = a2["WREL2"].astype(np.float32)
        else:
            nets = 1

    payload["NETS"] = np.array(nets, dtype=np.int32)
    payload["SWAPT"] = np.array(swapt, dtype=np.float32)

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_p, **payload)
    return out_p


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Extract Waffle NN weights from VEX mod files to NPZ.")
    parser.add_argument("nnw", help="Path to nnw.vex (main net).")
    parser.add_argument("--nnw2", default="", help="Optional path to nnw2.vex (opening net).")
    parser.add_argument(
        "--out",
        default=str(Path(__file__).with_name("weights.npz")),
        help="Output .npz path (default: weights.npz next to this module).",
    )
    args = parser.parse_args(argv)
    out_p = extract_vex_weights(args.nnw, args.nnw2 or None, args.out)
    print(f"Extracted weights to {out_p} ({out_p.stat().st_size / 1024:.1f} KiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
