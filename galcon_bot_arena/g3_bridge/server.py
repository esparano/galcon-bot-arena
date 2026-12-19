"""SQLite / TCP IPC bridge connecting Galcon Playtest (g3) mod to Python/C++/PyTorch bots.

Supports three modes:
  1. ``--mode local``  : polls ``local.sqlite`` directly and runs bots in-process.
  2. ``--mode worker`` : runs the full bot engine over localhost TCP (ideal in WSL2 for
                         C++ ``sim_core.so``, all 15 ``galcon-bot-arena`` bots, AClaybrook Gen 6.5,
                         and MiniZero 50-sim MCTS).
  3. ``--mode relay``  : runs on Windows (stdlib-only) with native NTFS SQLite WAL locking,
                         forwarding requests to the localhost TCP worker (<0.3 ms RTT).
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

# Ensure single-threaded BLAS/PyTorch on CPU to avoid OpenMP spin-wait contention
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS bridge_req (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    bot TEXT NOT NULL,
    side INTEGER NOT NULL,
    t REAL NOT NULL,
    state_json TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    created_ms INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS bridge_resp (
    req_id INTEGER PRIMARY KEY,
    orders_json TEXT NOT NULL,
    err TEXT NOT NULL DEFAULT '',
    ms REAL NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS bridge_meta (
    key TEXT PRIMARY KEY,
    val TEXT NOT NULL
);
"""


def _latest_weight_in(model_dir: Path) -> Optional[Path]:
    if not model_dir.is_dir():
        return None
    best_step = -1
    best_path: Optional[Path] = None
    for p in model_dir.glob("weight_iter_*.pt"):
        stem = p.stem
        try:
            step = int(stem.rsplit("_", 1)[-1])
        except ValueError:
            continue
        if step > best_step:
            best_step = step
            best_path = p
    return best_path


def _default_mz_model() -> str:
    arena_weights = Path(__file__).resolve().parents[1] / "bots" / "galconzero" / "weights"
    preferred = [
        arena_weights / "gz_1.0.0_iter388800_distill.pt",
        Path("/home/evan/minizero_runs/exp_20p_katago_rr_expand_rb/final_checkpoints/distilled_mcts200.pt"),
        Path(
            r"\\wsl.localhost\Ubuntu\home\evan\minizero_runs\exp_20p_katago_rr_expand_rb\final_checkpoints\distilled_mcts200.pt"
        ),
        arena_weights / "gz_0.7.4_iter78400.pt",
        Path("/home/evan/minizero_runs/exp_20p_v6_pcr_deep_boot_wafflenn/model/weight_iter_78400.pt"),
        Path(
            r"\\wsl.localhost\Ubuntu\home\evan\minizero_runs\exp_20p_v6_pcr_deep_boot_wafflenn\model\weight_iter_78400.pt"
        ),
        Path("/home/evan/minizero_runs/exp_20p_ms_explore_v2_pct/model/weight_iter_346500.pt"),
        Path(
            r"\\wsl.localhost\Ubuntu\home\evan\minizero_runs\exp_20p_ms_explore_v2_pct\model\weight_iter_346500.pt"
        ),
    ]
    for p in preferred:
        if p.is_file():
            return str(p)
    run_dirs = [
        Path("/home/evan/minizero_runs/exp_20p_v6_pcr_deep_boot_wafflenn/model"),
        Path(r"\\wsl.localhost\Ubuntu\home\evan\minizero_runs\exp_20p_v6_pcr_deep_boot_wafflenn\model"),
        Path("/home/evan/minizero_runs/exp_20p_ms_explore_v2_pct/model"),
        Path(r"\\wsl.localhost\Ubuntu\home\evan\minizero_runs\exp_20p_ms_explore_v2_pct\model"),
        Path("/home/evan/minizero_runs/exp_20p_etf_4l80_sim025_vs010_aux/model"),
        Path(r"\\wsl.localhost\Ubuntu\home\evan\minizero_runs\exp_20p_etf_4l80_sim025_vs010_aux\model"),
    ]
    for d in run_dirs:
        latest = _latest_weight_in(d)
        if latest is not None:
            return str(latest)
    candidates = [
        Path("/home/evan/minizero_runs/exp_6p_entity_tf_64d_redir_pct5/model/weight_iter_450000.pt"),
        Path(
            r"\\wsl.localhost\Ubuntu\home\evan\minizero_runs\exp_6p_entity_tf_64d_redir_pct5\model\weight_iter_450000.pt"
        ),
    ]
    for c in candidates:
        if c.is_file():
            return str(c)
    return str(candidates[0])


def _default_aclaybrook_root() -> str:
    candidates = [
        Path("/home/evan/AClaybrook-galcon"),
        Path(r"\\wsl.localhost\Ubuntu\home\evan\AClaybrook-galcon"),
    ]
    for c in candidates:
        if c.is_dir():
            return str(c)
    return str(candidates[0])


class G3BotDispatcher:
    """Lazy-loading dispatcher for MiniZero MCTS/Raw, AClaybrook Gen 6.5, and all galcon-bot-arena bots."""

    def __init__(
        self,
        *,
        mz_model: Optional[str] = None,
        mz_sims: int = 14,
        mz_sample_k: int = 4,
        mz_c_scale: float = 0.5,
        aclaybrook_root: Optional[str] = None,
        device: str = "cpu",
    ) -> None:
        self.mz_model = mz_model or _default_mz_model()
        self.mz_sims = int(mz_sims)
        self.mz_sample_k = int(mz_sample_k)
        self.mz_c_scale = float(mz_c_scale)
        self.aclaybrook_root = aclaybrook_root or _default_aclaybrook_root()
        self.device = str(device)
        # Keyed by (bot_key, seat_or_None): stateless neural models share one
        # loaded model (seat=None), while arena bots get one instance per seat
        # so mirror matches (e.g. wafflenn vs wafflenn) never share state.
        self._cache: Dict[Any, Any] = {}
        self._last_t: Dict[Any, float] = {}
        self._aclaybrook_added = False

        try:
            import torch
            torch.set_num_threads(1)
        except Exception:
            pass

    def _ensure_aclaybrook(self) -> None:
        if not self._aclaybrook_added:
            p = str(self.aclaybrook_root)
            if p not in sys.path and Path(p).is_dir():
                sys.path.insert(0, p)
            self._aclaybrook_added = True

    def _build_arena_sim(self, st: Dict[str, Any]):
        from galcon_bot_arena.sim.sim import Fleet, GalconSim, Planet

        w = float(st.get("w", 480.0))
        h = float(st.get("h", 320.0))
        hw, hh = 0.5 * w, 0.5 * h
        t = float(st.get("t", 0.0))
        limit_s = float(st.get("limit_s", 180.0))
        if limit_s <= 0:
            limit_s = 180.0
        allow_redir = bool(int(st.get("redir", 1)))

        planets = []
        for row in st.get("p", []):
            # [id, ownRel(1=me,2=opp,0=neut), ships, x, y, prod, rad]
            pid, own, ships, x, y, prod, rad = row
            planets.append(
                Planet(
                    id=int(pid),
                    owner=int(own),
                    ships=float(ships),
                    x=float(x) + hw,
                    y=float(y) + hh,
                    production=float(prod),
                    radius=float(rad) if float(rad) > 0 else (float(prod) + 70.0) * 12.0 / 85.0,
                )
            )
        fleets = []
        for row in st.get("f", []):
            # [id, ownRel, ships, x, y, srcId, tgtId, rad]
            fid, own, ships, x, y, src_id, tgt_id, rad = row
            fleets.append(
                Fleet(
                    id=int(fid),
                    owner=int(own),
                    ships=float(ships),
                    x=float(x) + hw,
                    y=float(y) + hh,
                    source=int(src_id),
                    target=int(tgt_id),
                    radius=float(rad),
                )
            )

        tick = max(0, int(round(t / 0.25)))
        max_ticks = max(tick + 40, int(round(limit_s / 0.25)))
        return GalconSim(
            planets,
            fleets,
            width=w,
            height=h,
            fleet_speed=40.0,
            tick_dt=0.25,
            max_ticks=max_ticks,
            tick=tick,
            allow_redirect=allow_redir,
            physics_substeps=5,
        )

    def _build_aclaybrook_sim(self, st: Dict[str, Any]):
        self._ensure_aclaybrook()
        import galcon.sim as ac_sim

        w = float(st.get("w", 480.0))
        h = float(st.get("h", 320.0))
        hw, hh = 0.5 * w, 0.5 * h
        t = float(st.get("t", 0.0))
        limit_s = float(st.get("limit_s", 180.0))
        if limit_s <= 0:
            limit_s = 180.0
        allow_redir = bool(int(st.get("redir", 1)))

        planets = [
            ac_sim.Planet(
                int(pid),
                int(own),
                float(ships),
                float(x) + hw,
                float(y) + hh,
                float(prod),
                float(rad) if float(rad) > 0 else (float(prod) + 70.0) * 12.0 / 85.0,
            )
            for pid, own, ships, x, y, prod, rad in st.get("p", [])
        ]
        fleets = [
            ac_sim.Fleet(
                id=int(fid),
                owner=int(own),
                ships=float(ships),
                x=float(x) + hw,
                y=float(y) + hh,
                source=int(src_id),
                target=int(tgt_id),
                radius=float(rad),
            )
            for fid, own, ships, x, y, src_id, tgt_id, rad in st.get("f", [])
        ]
        tick = max(0, int(round(t / 0.25)))
        max_ticks = max(tick + 40, int(round(limit_s / 0.25)))
        return ac_sim.GalconSim(
            planets,
            fleets,
            width=w,
            height=h,
            fleet_speed=40.0,
            tick_dt=0.25,
            max_ticks=max_ticks,
            tick=tick,
            allow_redirect=allow_redir,
            physics_substeps=5,
        )

    def _get_bot(self, key: str, seat: Optional[int] = None) -> Any:
        k = key.strip().lower()
        is_stateless_neural = (
            k in ("mz_mcts", "mz_raw", "gen6_pure", "gen6_search", "gen6")
            or k.startswith("mz_mcts:")
            or k.startswith("ac:")
        )
        cache_key = (key, None) if is_stateless_neural else (key, seat)
        if cache_key in self._cache:
            return self._cache[cache_key]

        if k in ("mz_mcts", "mz_raw") or k.startswith("mz_mcts:"):
            from galcon_bot_arena.g3_bridge.mcts_player import MiniZeroEntityMCTSPlayer

            sims = 0 if k == "mz_raw" else self.mz_sims
            if k.startswith("mz_mcts:"):
                sims = int(k.split(":", 1)[1])
            player = MiniZeroEntityMCTSPlayer(
                self.mz_model,
                simulations=sims,
                sample_k=self.mz_sample_k,
                c_scale=self.mz_c_scale,
                device=self.device,
            )
            self._cache[cache_key] = ("mz", player)
            return self._cache[cache_key]

        if k in ("gen6_pure", "gen6_search", "gen6") or k.startswith("ac:"):
            self._ensure_aclaybrook()
            from galcon.gbots_client import load_bot as load_ac_bot

            alias = k[3:] if k.startswith("ac:") else k
            ckpt = str(Path(self.aclaybrook_root) / "checkpoints" / "galcon_gen6_pure.pt") if alias.startswith("gen6") else None
            fn = load_ac_bot(alias, checkpoint=ckpt)
            self._cache[cache_key] = ("ac", fn)
            return self._cache[cache_key]

        # galcon-bot-arena bot (with or without "arena:" prefix) — one instance per seat
        from galcon_bot_arena.bots import make_bot

        arena_name = k[6:] if k.startswith("arena:") else k
        bot = make_bot(arena_name)
        self._cache[cache_key] = ("arena", bot)
        return self._cache[cache_key]

    def available_bots(self) -> List[str]:
        from galcon_bot_arena.bots import list_bots

        bots = ["mz_mcts", "mz_raw", "gen6_pure", "gen6_search"]
        bots.extend(f"arena:{b}" for b in list_bots())
        return bots

    def decide(
        self,
        bot_key: str,
        state: Dict[str, Any],
        *,
        side: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        seat: Optional[int] = None
        if side is not None:
            seat = int(side)
        elif "_side" in state and state["_side"] is not None:
            seat = int(state["_side"])
        elif "me" in state and state["me"] is not None:
            seat = int(state["me"])

        kind, impl = self._get_bot(bot_key, seat=seat)
        if kind == "mz":
            sim = self._build_arena_sim(state)
            limit_s = float(state.get("limit_s", 0.0))
            orders = impl.act(sim, 1, horizon_s=limit_s if limit_s > 0 else None)
            return self._encode_orders(orders, self._extract_last_value(impl))
        if kind == "ac":
            sim = self._build_aclaybrook_sim(state)
            orders = impl(sim, 1)
            return self._encode_orders(orders, self._extract_last_value(impl))
        # arena bot: reset seat instance when a new match starts (t went backwards)
        t_cur = float(state.get("t", 0.0))
        seat_key = (bot_key, seat)
        prev_t = self._last_t.get(seat_key)
        if prev_t is not None and t_cur < prev_t - 1e-6 and hasattr(impl, "reset"):
            impl.reset()
        self._last_t[seat_key] = t_cur
        sim = self._build_arena_sim(state)
        orders = impl.act(sim, 1)
        return self._encode_orders(orders, self._extract_last_value(impl))

    @staticmethod
    def _extract_last_value(impl: Any) -> Optional[float]:
        v = getattr(impl, "last_value", None)
        if v is None and hasattr(impl, "__self__"):
            v = getattr(impl.__self__, "last_value", None)
        if v is None:
            return None
        try:
            fv = float(v)
        except (TypeError, ValueError):
            return None
        if not (-1.5 <= fv <= 1.5):
            return None
        return max(-1.0, min(1.0, fv))

    @staticmethod
    def _encode_orders(
        orders: Sequence[Any],
        last_value: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for o in orders or []:
            cls = type(o).__name__
            if cls == "SendOrder":
                pct = max(1, min(100, int(round(float(o.percent)))))
                out.append({"k": "S", "s": int(o.src_id), "d": int(o.dst_id), "p": pct})
            elif cls == "RedirOrder":
                out.append({"k": "R", "f": int(o.fleet_id), "d": int(o.dst_id)})
        if last_value is not None:
            out.append({"k": "V", "v": round(float(last_value), 5)})
        return out


# ------------------------------------------------------------------ SQLite helpers

def _open_db(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=10.0, isolation_level=None)
    conn.execute("PRAGMA busy_timeout=10000;")
    for attempt in range(20):
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.executescript(SCHEMA_SQL)
            return conn
        except sqlite3.OperationalError:
            if attempt == 19:
                conn.close()
                raise
            time.sleep(0.05)
    return conn


def _update_heartbeat(conn: sqlite3.Connection, bots_csv: str) -> None:
    now_ms = str(int(time.time() * 1000))
    try:
        conn.execute(
            "INSERT INTO bridge_meta(key, val) VALUES('heartbeat_ms', ?) "
            "ON CONFLICT(key) DO UPDATE SET val=excluded.val",
            (now_ms,),
        )
        conn.execute(
            "INSERT INTO bridge_meta(key, val) VALUES('bots', ?) "
            "ON CONFLICT(key) DO UPDATE SET val=excluded.val",
            (bots_csv,),
        )
    except sqlite3.OperationalError:
        pass


def _serve_sqlite_loop(
    db_path: Path,
    handler: Callable[[str, Dict[str, Any]], List[Dict[str, Any]]],
    bots_csv: str,
    *,
    poll_s: float = 0.004,
    verbose: bool = True,
    stop_event: Optional[Any] = None,
) -> None:
    conn = _open_db(db_path)
    # Clear any stale pending rows from a prior crashed session
    conn.execute("UPDATE bridge_req SET status='stale' WHERE status='pending'")
    _update_heartbeat(conn, bots_csv)
    last_hb = time.monotonic()
    handled = 0

    if verbose:
        print(f"[g3_bridge] Watching {db_path} (poll={poll_s*1000:.1f}ms)", flush=True)

    try:
        while stop_event is None or not stop_event.is_set():
            now = time.monotonic()
            if now - last_hb >= 1.0:
                _update_heartbeat(conn, bots_csv)
                last_hb = now

            try:
                rows = conn.execute(
                    "SELECT id, bot, side, state_json FROM bridge_req WHERE status='pending' ORDER BY id ASC LIMIT 8"
                ).fetchall()
            except sqlite3.OperationalError:
                time.sleep(poll_s)
                continue

            if not rows:
                time.sleep(poll_s)
                continue

            for req_id, bot_key, req_side, state_json in rows:
                t0 = time.perf_counter()
                err_msg = ""
                orders: List[Dict[str, Any]] = []
                try:
                    st = json.loads(state_json)
                    if isinstance(st, dict) and "_side" not in st:
                        st["_side"] = int(req_side)
                    orders = handler(str(bot_key), st)
                except Exception as exc:
                    err_msg = f"{type(exc).__name__}: {exc}"
                    print(f"[g3_bridge] req={req_id} bot={bot_key} ERROR: {err_msg}", flush=True)
                ms = (time.perf_counter() - t0) * 1000.0
                try:
                    conn.execute(
                        "INSERT OR REPLACE INTO bridge_resp(req_id, orders_json, err, ms) VALUES(?, ?, ?, ?)",
                        (int(req_id), json.dumps(orders, separators=(",", ":")), err_msg, float(ms)),
                    )
                    conn.execute("UPDATE bridge_req SET status='done' WHERE id=?", (int(req_id),))
                except sqlite3.OperationalError:
                    pass
                handled += 1
                if verbose and (handled <= 10 or handled % 25 == 0 or err_msg):
                    print(
                        f"[g3_bridge] req={req_id} bot={bot_key} -> {len(orders)} orders in {ms:.1f} ms",
                        flush=True,
                    )

            # Periodically prune old completed rows to keep local.sqlite tiny
            if handled % 100 == 0:
                try:
                    conn.execute("DELETE FROM bridge_req WHERE status != 'pending' AND id < (SELECT MAX(id)-200 FROM bridge_req)")
                    conn.execute("DELETE FROM bridge_resp WHERE req_id < (SELECT MAX(req_id)-200 FROM bridge_resp)")
                except sqlite3.OperationalError:
                    pass
    except KeyboardInterrupt:
        print("\n[g3_bridge] Shutting down cleanly.", flush=True)
    finally:
        conn.close()


# ------------------------------------------------------------------ TCP Worker / Relay

def run_tcp_worker(
    host: str,
    port: int,
    dispatcher: G3BotDispatcher,
    *,
    preload: Sequence[str] = (),
) -> None:
    import threading

    for b in preload:
        try:
            t0 = time.perf_counter()
            dispatcher._get_bot(b)
            print(f"[g3_worker] Preloaded {b} in {(time.perf_counter()-t0)*1000:.0f} ms", flush=True)
        except Exception as exc:
            print(f"[g3_worker] Preload {b} skipped: {exc}", flush=True)

    decide_lock = threading.Lock()

    def _handle_client(conn_sock: socket.socket, addr: Any) -> None:
        conn_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        print(f"[g3_worker] Relay connected from {addr}", flush=True)
        try:
            with conn_sock:
                rfile = conn_sock.makefile("r", encoding="utf-8")
                wfile = conn_sock.makefile("w", encoding="utf-8")
                for line in rfile:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        msg = json.loads(line)
                        if msg.get("op") == "list":
                            resp = {"ok": True, "bots": dispatcher.available_bots()}
                        else:
                            with decide_lock:
                                orders = dispatcher.decide(str(msg["bot"]), msg["state"])
                            resp = {"ok": True, "orders": orders}
                    except Exception as exc:
                        resp = {"ok": False, "err": f"{type(exc).__name__}: {exc}", "orders": []}
                    wfile.write(json.dumps(resp, separators=(",", ":")) + "\n")
                    wfile.flush()
        except OSError:
            pass

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((host, port))
    srv.listen(8)
    print(f"[g3_worker] Listening on {host}:{port} (bots: {len(dispatcher.available_bots())})", flush=True)

    try:
        while True:
            conn_sock, addr = srv.accept()
            threading.Thread(target=_handle_client, args=(conn_sock, addr), daemon=True).start()
    except KeyboardInterrupt:
        print("\n[g3_worker] Shutting down cleanly.", flush=True)
    finally:
        srv.close()


def run_sqlite_relay(
    db_path: Path,
    host: str,
    port: int,
    *,
    poll_s: float = 0.004,
    stop_event: Optional[Any] = None,
) -> None:
    """Windows-native SQLite WAL poller forwarding bot inference over localhost TCP to WSL2 worker."""
    print(f"[g3_relay] Connecting to worker {host}:{port} ...", flush=True)
    sock = None
    for _ in range(60):
        try:
            sock = socket.create_connection((host, port), timeout=5.0)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.settimeout(30.0)
            break
        except OSError:
            time.sleep(0.25)
    if sock is None:
        raise RuntimeError(f"Could not connect to g3_worker at {host}:{port}")

    rfile = sock.makefile("r", encoding="utf-8")
    wfile = sock.makefile("w", encoding="utf-8")

    wfile.write(json.dumps({"op": "list"}) + "\n")
    wfile.flush()
    info = json.loads(rfile.readline())
    bots_csv = ",".join(info.get("bots", []))
    print(f"[g3_relay] Connected! Available bots: {bots_csv}", flush=True)

    def _forward(bot_key: str, state: Dict[str, Any]) -> List[Dict[str, Any]]:
        wfile.write(json.dumps({"bot": bot_key, "state": state}, separators=(",", ":")) + "\n")
        wfile.flush()
        raw = rfile.readline()
        if not raw:
            raise ConnectionError("Worker disconnected")
        resp = json.loads(raw)
        if not resp.get("ok"):
            raise RuntimeError(resp.get("err", "worker error"))
        return resp.get("orders", [])

    try:
        _serve_sqlite_loop(db_path, _forward, bots_csv, poll_s=poll_s, stop_event=stop_event)
    finally:
        sock.close()


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Galcon Playtest (g3) mod SQLite/TCP bot bridge.")
    parser.add_argument("--mode", choices=["local", "worker", "relay"], default="local")
    parser.add_argument(
        "--db",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "g3_mod" / "nnarcade" / "local.sqlite",
        help="Path to g3 mod local.sqlite",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=17420)
    parser.add_argument("--mz-model", default=None, help="MiniZero Entity Transformer TorchScript .pt path")
    parser.add_argument("--mz-sims", type=int, default=14, help="MCTS simulations for mz_mcts (0=raw, default 14 <=50ms)")
    parser.add_argument("--mz-sample-k", type=int, default=4, help="Sampled MCTS K for mz_mcts (default 4)")
    parser.add_argument("--mz-c-scale", type=float, default=0.5, help="Gumbel sigma c_scale for mz_mcts (default 0.5)")
    parser.add_argument("--aclaybrook-root", default=None, help="Path to AClaybrook-galcon repo")
    parser.add_argument("--device", default="cpu", help="PyTorch device (cpu or cuda)")
    parser.add_argument("--poll-ms", type=float, default=4.0, help="SQLite poll interval in ms")
    parser.add_argument("--preload", default="mz_mcts,gen6_pure", help="Comma-separated bots to warm up at start")
    args = parser.parse_args(argv)

    preload = [b.strip() for b in args.preload.split(",") if b.strip()]

    if args.mode == "relay":
        run_sqlite_relay(args.db, args.host, args.port, poll_s=args.poll_ms / 1000.0)
        return 0

    dispatcher = G3BotDispatcher(
        mz_model=args.mz_model,
        mz_sims=args.mz_sims,
        mz_sample_k=args.mz_sample_k,
        mz_c_scale=args.mz_c_scale,
        aclaybrook_root=args.aclaybrook_root,
        device=args.device,
    )

    if args.mode == "worker":
        run_tcp_worker(args.host, args.port, dispatcher, preload=preload)
        return 0

    for b in preload:
        try:
            dispatcher._get_bot(b)
            print(f"[g3_bridge] Preloaded {b}", flush=True)
        except Exception as exc:
            print(f"[g3_bridge] Preload {b} skipped: {exc}", flush=True)
    bots_csv = ",".join(dispatcher.available_bots())
    _serve_sqlite_loop(args.db, dispatcher.decide, bots_csv, poll_s=args.poll_ms / 1000.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
