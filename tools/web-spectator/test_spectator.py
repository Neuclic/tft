"""End-to-end tests for `tools/web-spectator` (`spectator_engine.py` & `server.py`).

Covers:
- S19 metadata & portrait loading + M5 Dual-Brain policy discovery (`TFT-A2`, `TFT-A1`, `TFT-A0-BC`, `HeuristicS19Bot`)
- Full 8-player autonomous spectator matches for BOTH `HeuristicS19Bot` and live neural `TFT-A2` (with Rust `tft-search`)
- Policy weight cache & session-isolated cloning (`_POLICY_CACHE`)
- Live HTTP server REST API (`/api/metadata`, `/api/session/new` policy selection & error handling,
  `/api/session/{id}/status` neural telemetry, `/api/session/{id}/events`, `/api/session/{id}/combat/{idx}`, `/portraits/*`)
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from server import create_spectator_server  # noqa: E402
from spectator_engine import (  # noqa: E402
    DEFAULT_CHECKPOINTS_DIR,
    DEFAULT_S19_DATA_DIR,
    PORTRAITS_DIR,
    SpectatorSession,
    SpectatorSessionManager,
    discover_spectator_policies,
    get_cached_neural_policy,
    load_spectator_metadata,
)


def _http_json(url: str, method: str = "GET", payload: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = Request(url, data=data, headers=headers, method=method)
    with urlopen(req, timeout=20) as resp:
        raw = resp.read().decode("utf-8")
        return resp.status, json.loads(raw)


def _http_bytes(url: str) -> tuple[int, str, bytes]:
    with urlopen(url, timeout=15) as resp:
        return resp.status, resp.headers.get("Content-Type", ""), resp.read()


class TestSpectatorEngineAndServer(unittest.TestCase):
    def test_metadata_completeness_portraits_and_m5_policies(self) -> None:
        meta = load_spectator_metadata(DEFAULT_S19_DATA_DIR, PORTRAITS_DIR, DEFAULT_CHECKPOINTS_DIR)
        self.assertEqual(meta["set_id"], "S19")
        self.assertEqual(meta["patch"], "19.1b")
        self.assertEqual(len(meta["champions"]), 62)
        self.assertEqual(len(meta["items"]), 64)  # 60 items.json + 4 built-in consumables
        self.assertEqual(len(meta["traits"]), 28)
        self.assertEqual(len(meta["augments"]), 28)

        # Verify GPU v3/v2/v1 + M5 policy catalog & default selection
        policies = meta["policies"]
        self.assertEqual(
            [p["id"] for p in policies],
            [
                "tft_gpu_28m_a4",
                "tft_gpu_28m_a4_dplus_r2c",
                "tft_gpu_28m_exploiter_v2",
                "tft_gpu_28m_a3",
                "tft_gpu_28m_bc_v2",
                "tft_gpu_28m_a2",
                "tft_a3_164k",
                "tft_a2",
                "tft_a1",
                "tft_a0_bc",
                "heuristic",
            ],
        )
        by_id = {p["id"]: p for p in policies}
        expected_default = "tft_gpu_28m_a4" if by_id["tft_gpu_28m_a4"]["available"] else "tft_a2"
        self.assertEqual(meta["default_policy"], expected_default)
        required_keys = {
            "id",
            "label",
            "short_label",
            "kind",
            "model_id",
            "checkpoint_path",
            "available",
            "default",
            "description",
        }
        for p in policies:
            self.assertTrue(required_keys.issubset(p.keys()), f"Missing policy keys in {p}")
            if p["id"] in ("tft_a2", "tft_a1", "tft_a0_bc", "heuristic"):
                self.assertTrue(p["available"], f"Expected policy {p['id']} to be available on disk")
            if p["kind"] == "neural" and p["available"]:
                self.assertIsNotNone(p["checkpoint_path"])
                self.assertTrue(Path(p["checkpoint_path"]).is_file())
            elif p["kind"] != "neural":
                self.assertIsNone(p["checkpoint_path"])
        defaults = [p["id"] for p in policies if p["default"]]
        self.assertEqual(defaults, [expected_default])

        # Verify fallback default when checkpoints directory has no M5 weights
        with tempfile.TemporaryDirectory() as tmp_dir:
            fb_policies, fb_default = discover_spectator_policies(tmp_dir)
            self.assertEqual(fb_default, "heuristic")
            fb_by_id = {p["id"]: p for p in fb_policies}
            self.assertFalse(fb_by_id["tft_a2"]["available"])
            self.assertTrue(fb_by_id["heuristic"]["available"])
            self.assertTrue(fb_by_id["heuristic"]["default"])

        ahri = meta["champions"]["TFT19_Ahri"]
        self.assertEqual(ahri["portrait_url"], "/portraits/TFT19_Ahri.png")
        self.assertEqual(ahri["cost"], 4)
        self.assertEqual(len(ahri["hp"]), 3)
        self.assertEqual(len(ahri["ad"]), 3)
        self.assertIn("zh_name", ahri)

        # Verify built-in consumable metadata
        self.assertTrue(meta["items"]["TFT_Item_MagneticRemover"]["is_consumable"])
        self.assertEqual(meta["items"]["TFT_Item_MagneticRemover"]["category"], "Consumable")

    def test_full_game_session_heuristic_with_and_without_online_search(self) -> None:
        for use_search in (True, False):
            with self.subTest(use_online_search=use_search):
                sess = SpectatorSession(
                    session_id=f"test_heur_{int(use_search)}",
                    seed=2026,
                    use_online_search=use_search,
                    data_dir=DEFAULT_S19_DATA_DIR,
                    policy="heuristic",
                )
                sess.start()
                finished = sess.wait(timeout=60.0)
                self.assertTrue(finished, "Heuristic SpectatorSession did not finish within 60s")

                st = sess.status_dict()
                self.assertTrue(st["finished"])
                self.assertFalse(st["running"])
                self.assertIsNone(st["error"], f"Session errored: {st['error']}")
                self.assertEqual(st["policy"], "heuristic")
                self.assertEqual(st["policy_kind"], "heuristic")
                self.assertEqual(st["model_id"], "HeuristicS19Bot")
                self.assertIsNone(st["neural_stats"])
                self.assertEqual(st["desync_count"], 0)
                self.assertIn(st["placement"], range(1, 9))
                self.assertGreater(st["total_rounds"], 5)
                self.assertGreater(st["total_events"], 30)
                self.assertGreater(st["combats_stored"], 5)

                ev_resp = sess.get_events(since=0, limit=2000)
                events = ev_resp["events"]
                self.assertEqual(len(events), st["total_events"])
                # Monotonic 1-indexed seqs
                self.assertEqual([e["seq"] for e in events], list(range(1, len(events) + 1)))

                kinds = {e["kind"] for e in events}
                self.assertIn("round_start", kinds)
                self.assertIn("action", kinds)
                self.assertIn("auto_scout", kinds)
                self.assertIn("carousel_pick", kinds)
                self.assertIn("combat_start", kinds)
                self.assertIn("combat_end", kinds)
                self.assertEqual(events[-1]["kind"], "game_over")
                self.assertEqual(events[-1]["policy"], "heuristic")
                self.assertEqual(events[-1]["policy_kind"], "heuristic")
                self.assertIsNone(events[-1]["neural_stats"])

                if use_search:
                    self.assertIn("search_plan", kinds)
                    self.assertGreater(st["search_calls"], 3)
                    search_events = [e for e in events if e["kind"] == "search_plan"]
                    for se in search_events:
                        d = se["detail"]
                        self.assertEqual(d["used_backend"], "rust_solver")
                        self.assertIn("baseline_win_rate", d)
                        self.assertIn("best_win_rate", d)
                        self.assertIn("move_instructions", d)
                        self.assertIn("equip_instructions", d)
                        self.assertGreater(d["total_combats_run"], 0)
                else:
                    self.assertNotIn("search_plan", kinds)
                    self.assertEqual(st["search_calls"], 0)

                # Verify board & opponent unit coordinates + combat ReplayRecording JSON integrity
                for ev in events:
                    state = ev["state"]
                    for bu in state["board"]:
                        self.assertIn(bu["row"], range(4, 8))
                        self.assertIn(bu["col"], range(0, 7))
                        self.assertIn(bu["tile_id"], range(28, 56))
                        self.assertEqual(bu["team"], "Blue")
                    for opp in state["opponents"]:
                        for ou in opp["units"]:
                            self.assertIn(ou["local_row"], range(0, 4))
                            self.assertIn(ou["col"], range(0, 7))
                            self.assertEqual(ou["team"], "Red")

                combat_starts = [e for e in events if e["kind"] == "combat_start"]
                self.assertGreater(len(combat_starts), 5)
                has_pve = any(e["detail"]["is_pve"] for e in combat_starts)
                has_pvp = any(not e["detail"]["is_pve"] for e in combat_starts)
                self.assertTrue(has_pve, "Expected PvE combat replay events")
                self.assertTrue(has_pvp, "Expected PvP combat replay events")

                for cs_ev in combat_starts:
                    c_idx = cs_ev["detail"]["combat_idx"]
                    raw_replay = sess.get_combat_replay_json(c_idx)
                    self.assertIsNotNone(raw_replay)
                    assert raw_replay is not None
                    rep = json.loads(raw_replay)
                    self.assertEqual(rep["board"], {"rows": 8, "cols": 7})
                    self.assertIn("frames", rep)
                    self.assertIn("units_meta", rep)
                    self.assertIn("events", rep)
                    self.assertIn("outcome", rep)
                    self.assertIn(rep["outcome"]["winner"], ("Blue", "Red", "Draw"))

    def test_full_game_session_neural_tft_a2_with_online_search(self) -> None:
        sess = SpectatorSession(
            session_id="test_tft_a2",
            seed=2026,
            use_online_search=True,
            data_dir=DEFAULT_S19_DATA_DIR,
            policy="tft_a2",
        )
        sess.start()
        finished = sess.wait(timeout=90.0)
        self.assertTrue(finished, "TFT-A2 SpectatorSession did not finish within 90s")

        st = sess.status_dict()
        self.assertTrue(st["finished"])
        self.assertFalse(st["running"])
        self.assertIsNone(st["error"], f"TFT-A2 session errored: {st['error']}")
        self.assertEqual(st["policy"], "tft_a2")
        self.assertEqual(st["policy_label"], "TFT-A2 (M5 164K 轻量双脑)")
        self.assertEqual(st["policy_kind"], "neural")
        self.assertEqual(st["model_id"], "TFT-A2")
        self.assertEqual(st["vocab_hash"], "2dd7d2bc34c1accd")
        self.assertEqual(st["desync_count"], 0)
        self.assertIn(st["placement"], range(1, 9))
        self.assertIsNotNone(st["challenger_lp"])
        self.assertGreater(st["total_rounds"], 5)
        self.assertGreater(st["search_calls"], 0)

        ns = st["neural_stats"]
        self.assertIsNotNone(ns)
        assert ns is not None
        self.assertGreater(ns["calls"], 10)
        self.assertGreater(ns["mean_ms"], 0.0)
        self.assertLess(ns["p95_ms"], 30.0)
        self.assertGreater(ns["param_count"], 100_000)
        self.assertIsInstance(ns["last_value"], float)
        self.assertGreaterEqual(ns["last_winrate_pred"], 0.0)
        self.assertLessEqual(ns["last_winrate_pred"], 1.0)
        self.assertGreaterEqual(ns["last_entropy"], 0.0)
        self.assertLessEqual(ns["last_log_prob"], 0.0)

        ev_resp = sess.get_events(since=0, limit=2000)
        events = ev_resp["events"]
        self.assertEqual(len(events), st["total_events"])
        self.assertEqual([e["seq"] for e in events], list(range(1, len(events) + 1)))

        kinds = {e["kind"] for e in events}
        for req_kind in (
            "round_start",
            "action",
            "auto_scout",
            "search_plan",
            "carousel_pick",
            "combat_start",
            "combat_end",
            "game_over",
        ):
            self.assertIn(req_kind, kinds, f"Missing expected event kind {req_kind} in TFT-A2 match")

        # Verify `round_start` and `game_over` carry locked policy fields
        round_starts = [e for e in events if e["kind"] == "round_start"]
        self.assertGreater(len(round_starts), 5)
        for rs in round_starts:
            self.assertEqual(rs["policy"], "tft_a2")
            self.assertEqual(rs["policy_kind"], "neural")
            self.assertEqual(rs["model_id"], "TFT-A2")
            self.assertEqual(rs["detail"]["policy"], "tft_a2")

        go = events[-1]
        self.assertEqual(go["kind"], "game_over")
        self.assertEqual(go["policy"], "tft_a2")
        self.assertEqual(go["policy_kind"], "neural")
        self.assertEqual(go["model_id"], "TFT-A2")
        self.assertEqual(go["neural_stats"]["calls"], ns["calls"])
        self.assertEqual(go["detail"]["neural_stats"]["calls"], ns["calls"])

        # Verify neural Brain-1 `action` events carry `neural` telemetry & Chinese `reason`
        neural_actions = [
            e
            for e in events
            if e["kind"] == "action" and not e["detail"].get("from_online_search", False)
        ]
        self.assertGreater(len(neural_actions), 5)
        for na in neural_actions:
            self.assertIn("neural", na)
            self.assertIn("reason", na)
            self.assertEqual(na["neural"]["model_id"], "TFT-A2")
            self.assertGreater(na["neural"]["inference_ms"], 0.0)
            self.assertIn("value", na["neural"])
            self.assertIn("winrate_pred", na["neural"])
            self.assertIn("entropy", na["neural"])
            self.assertIn("log_prob", na["neural"])
            self.assertIn("TFT-A2", na["reason"])
            self.assertEqual(na["detail"]["neural"], na["neural"])
            self.assertEqual(na["detail"]["reason"], na["reason"])

        # Verify combat replays remain intact
        combat_starts = [e for e in events if e["kind"] == "combat_start"]
        self.assertGreater(len(combat_starts), 5)
        raw_replay = sess.get_combat_replay_json(combat_starts[0]["detail"]["combat_idx"])
        self.assertIsNotNone(raw_replay)
        assert raw_replay is not None
        rep = json.loads(raw_replay)
        self.assertEqual(rep["board"], {"rows": 8, "cols": 7})
        self.assertIn(rep["outcome"]["winner"], ("Blue", "Red", "Draw"))

    def test_neural_policy_cache_and_secondary_policy_tft_a1(self) -> None:
        ckpt_a2 = DEFAULT_CHECKPOINTS_DIR / "TFT-A2.ckpt.json"
        p1 = get_cached_neural_policy(ckpt_a2, data_dir=DEFAULT_S19_DATA_DIR, clone_for_session=True)
        t0 = time.perf_counter()
        p2 = get_cached_neural_policy(ckpt_a2, data_dir=DEFAULT_S19_DATA_DIR, clone_for_session=True)
        clone_ms = (time.perf_counter() - t0) * 1000.0
        self.assertIsNot(p1, p2)
        self.assertEqual(p1.vocab_hash, p2.vocab_hash)
        self.assertLess(clone_ms, 50.0, f"Expected fast cached clone, took {clone_ms:.2f}ms")

        sess = SpectatorSession(
            session_id="test_tft_a1",
            seed=2027,
            use_online_search=False,
            data_dir=DEFAULT_S19_DATA_DIR,
            policy="tft_a1",
        )
        sess.start()
        self.assertTrue(sess.wait(timeout=60.0), "TFT-A1 session did not finish within 60s")
        st = sess.status_dict()
        self.assertIsNone(st["error"])
        self.assertEqual(st["policy"], "tft_a1")
        self.assertEqual(st["policy_kind"], "neural")
        self.assertEqual(st["model_id"], "TFT-A1")
        self.assertEqual(st["desync_count"], 0)
        self.assertIsNotNone(st["neural_stats"])
        self.assertGreater(st["neural_stats"]["calls"], 10)

    def test_lru_session_manager_eviction(self) -> None:
        mgr = SpectatorSessionManager(data_dir=DEFAULT_S19_DATA_DIR, max_sessions=2)
        s1 = mgr.create_session(seed=101, use_online_search=False, policy="heuristic")
        s2 = mgr.create_session(seed=102, use_online_search=False, policy="heuristic")
        s3 = mgr.create_session(seed=103, use_online_search=False, policy="heuristic")
        self.assertIsNone(mgr.get_session(s1.session_id))
        self.assertIsNotNone(mgr.get_session(s2.session_id))
        self.assertIsNotNone(mgr.get_session(s3.session_id))
        s2.wait(timeout=45.0)
        s3.wait(timeout=45.0)

    def test_live_http_server_all_endpoints_policies_and_portraits(self) -> None:
        srv = create_spectator_server(
            host="127.0.0.1",
            port=0,
            data_dir=DEFAULT_S19_DATA_DIR,
            checkpoints_dir=DEFAULT_CHECKPOINTS_DIR,
            warm_solver=True,
            quiet=True,
        )
        port = srv.server_address[1]
        base = f"http://127.0.0.1:{port}"
        t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
        t.start()
        try:
            # 1. GET /api/metadata (includes GPU v2/v1 + M5 policies & default_policy)
            st_code, meta = _http_json(f"{base}/api/metadata")
            self.assertEqual(st_code, 200)
            self.assertEqual(meta["set_id"], "S19")
            self.assertEqual(len(meta["champions"]), 62)
            by_id = {p["id"]: p for p in meta["policies"]}
            expected_default = "tft_gpu_28m_a4" if by_id["tft_gpu_28m_a4"]["available"] else "tft_a2"
            self.assertEqual(meta["default_policy"], expected_default)
            self.assertEqual(len(meta["policies"]), 11)

            # 1b. GET /replays/ comparator & /web-replay/ debugger
            rep_code, rep_mime, rep_bytes = _http_bytes(
                f"{base}/replays/compare_TFT-GPU-28M-A2_vs_TFT-GPU-28M-A4.html"
            )
            self.assertEqual(rep_code, 200)
            self.assertIn("text/html", rep_mime)
            self.assertIn(b"TFT-GPU-28M-A4", rep_bytes)

            wr_code, wr_mime, wr_bytes = _http_bytes(f"{base}/web-replay/")
            self.assertEqual(wr_code, 200)
            self.assertIn("text/html", wr_mime)
            self.assertIn(b"<html", wr_bytes.lower())

            # 2. GET /portraits/TFT19_Ahri.png
            p_code, p_mime, p_bytes = _http_bytes(f"{base}/portraits/TFT19_Ahri.png")
            self.assertEqual(p_code, 200)
            self.assertEqual(p_mime, "image/png")
            self.assertTrue(p_bytes.startswith(b"\x89PNG"))

            # 3. Path traversal rejection
            with self.assertRaises(HTTPError) as ctx:
                urlopen(f"{base}/portraits/../../README.md", timeout=5)
            self.assertIn(ctx.exception.code, (403, 404))

            # 4. POST /api/session/new with omitted `policy` -> defaults to flagship GPU A4 (or M5 A2)
            c_code, created = _http_json(
                f"{base}/api/session/new",
                method="POST",
                payload={"seed": 202607, "use_online_search": True},
            )
            self.assertEqual(c_code, 200)
            sid = created["session_id"]
            self.assertEqual(created["seed"], 202607)
            self.assertTrue(created["use_online_search"])
            self.assertEqual(created["policy"], expected_default)
            self.assertEqual(created["policy_kind"], "neural")
            expected_model_id = by_id[expected_default]["model_id"]
            self.assertEqual(created["model_id"], expected_model_id)
            self.assertEqual(created["policy_label"], by_id[expected_default]["label"])

            # 5. Poll GET /api/session/{id}/status + incremental GET /api/session/{id}/events
            collected_events: list[dict] = []
            since = 0
            deadline = time.monotonic() + 90.0
            final_status = None
            while time.monotonic() < deadline:
                _, st_obj = _http_json(f"{base}/api/session/{sid}/status")
                _, ev_obj = _http_json(f"{base}/api/session/{sid}/events?since={since}&limit=100")
                for ev in ev_obj["events"]:
                    collected_events.append(ev)
                    since = max(since, int(ev["seq"]))
                if st_obj["finished"] and since >= st_obj["total_events"]:
                    final_status = st_obj
                    break
                time.sleep(0.08)

            self.assertIsNotNone(final_status, "HTTP default neural session did not finish within 90s")
            assert final_status is not None
            self.assertIsNone(final_status["error"])
            self.assertEqual(final_status["policy"], expected_default)
            self.assertEqual(final_status["policy_kind"], "neural")
            self.assertEqual(final_status["model_id"], expected_model_id)
            self.assertEqual(final_status["vocab_hash"], "2dd7d2bc34c1accd")
            self.assertEqual(final_status["desync_count"], 0)
            self.assertIsNotNone(final_status["neural_stats"])
            self.assertGreater(final_status["neural_stats"]["calls"], 10)
            self.assertIn(final_status["placement"], range(1, 9))
            self.assertEqual(len(collected_events), final_status["total_events"])
            self.assertEqual(collected_events[-1]["kind"], "game_over")
            self.assertGreater(final_status["search_calls"], 0)

            # 6. GET /api/session/{id}/combat/{combat_idx}
            pvp_starts = [
                e for e in collected_events if e["kind"] == "combat_start" and not e["detail"]["is_pve"]
            ]
            self.assertGreater(len(pvp_starts), 0)
            c_idx = pvp_starts[0]["detail"]["combat_idx"]
            r_code, replay = _http_json(f"{base}/api/session/{sid}/combat/{c_idx}")
            self.assertEqual(r_code, 200)
            self.assertEqual(replay["board"], {"rows": 8, "cols": 7})
            self.assertGreater(len(replay["units_meta"]), 0)
            self.assertGreater(len(replay["frames"]), 0)
            self.assertIn(replay["outcome"]["winner"], ("Blue", "Red", "Draw"))

            # 7. POST /api/session/new with explicit `policy="heuristic"` (backward-compat M4 comparison)
            h_code, h_created = _http_json(
                f"{base}/api/session/new",
                method="POST",
                payload={"seed": 202607, "policy": "heuristic", "use_online_search": False},
            )
            self.assertEqual(h_code, 200)
            self.assertEqual(h_created["policy"], "heuristic")
            self.assertEqual(h_created["policy_kind"], "heuristic")
            self.assertEqual(h_created["model_id"], "HeuristicS19Bot")
            h_sid = h_created["session_id"]
            h_deadline = time.monotonic() + 45.0
            h_final = None
            while time.monotonic() < h_deadline:
                _, h_st = _http_json(f"{base}/api/session/{h_sid}/status")
                if h_st["finished"]:
                    h_final = h_st
                    break
                time.sleep(0.08)
            self.assertIsNotNone(h_final)
            assert h_final is not None
            self.assertIsNone(h_final["error"])
            self.assertIsNone(h_final["neural_stats"])

            # 8. POST /api/session/new with custom `checkpoint_path` (`TFT-A0-BC.ckpt.json`)
            bc_path = str(DEFAULT_CHECKPOINTS_DIR / "TFT-A0-BC.ckpt.json")
            bc_code, bc_created = _http_json(
                f"{base}/api/session/new",
                method="POST",
                payload={"seed": 202609, "checkpoint_path": bc_path, "use_online_search": False},
            )
            self.assertEqual(bc_code, 200)
            self.assertEqual(bc_created["policy_kind"], "neural")
            self.assertEqual(bc_created["model_id"], "TFT-A0-BC")
            bc_sid = bc_created["session_id"]
            bc_deadline = time.monotonic() + 45.0
            while time.monotonic() < bc_deadline:
                _, bc_st = _http_json(f"{base}/api/session/{bc_sid}/status")
                if bc_st["finished"]:
                    self.assertIsNone(bc_st["error"])
                    self.assertEqual(bc_st["desync_count"], 0)
                    break
                time.sleep(0.08)

            # 9. Invalid policy / missing checkpoint_path -> HTTP 400 JSON
            with self.assertRaises(HTTPError) as ctx_bad_pol:
                _http_json(
                    f"{base}/api/session/new",
                    method="POST",
                    payload={"seed": 1, "policy": "unknown_policy_xyz"},
                )
            self.assertEqual(ctx_bad_pol.exception.code, 400)
            err_body = json.loads(ctx_bad_pol.exception.read().decode("utf-8"))
            self.assertIn("error", err_body)

            with self.assertRaises(HTTPError) as ctx_bad_ckpt:
                _http_json(
                    f"{base}/api/session/new",
                    method="POST",
                    payload={"seed": 1, "checkpoint_path": "E:/TFT/does_not_exist.ckpt.json"},
                )
            self.assertEqual(ctx_bad_ckpt.exception.code, 400)

            # 10. Missing session / missing combat -> 404 JSON
            with self.assertRaises(HTTPError) as ctx404:
                urlopen(f"{base}/api/session/does_not_exist/status", timeout=5)
            self.assertEqual(ctx404.exception.code, 404)
            with self.assertRaises(HTTPError) as ctx_c404:
                urlopen(f"{base}/api/session/{sid}/combat/9999", timeout=5)
            self.assertEqual(ctx_c404.exception.code, 404)
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
