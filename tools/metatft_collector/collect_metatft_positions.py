#!/usr/bin/env python3
"""MetaTFT App positioning / battle-board collector.

Discovers App-recorded match UUIDs from MetaTFT's public pro + regional ladder
leaderboards (players flagged ``stats.appMatches``) and their public profile
pages (``app_matches[].match_data_url``), then downloads the public App
recording JSON from matches3.metatft.com.

Only public, unauthenticated endpoints that the metatft.com website itself
calls are used. No keys, no client injection.

Stdlib only (works on Grant's Python 3.11 and the Linux box).

Stop gracefully: create a file named STOP in the data dir.
"""
from __future__ import annotations

import argparse
import datetime as dt
import gzip
import json
import logging
import logging.handlers
import os
import random
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from pathlib import Path

LB_URL = "https://api.metatft.com/tft-leaderboard/v2/{region}?offset=0&limit=1000"
PROFILE_URL = (
    "https://api.metatft.com/public/profile/lookup_by_riotid/{region}/{name}/{tag}?source=full_profile"
)
MATCH_URL = "https://matches3.metatft.com/{uuid}.json"
UUID_RE = re.compile(r"^[0-9a-fA-F-]{36}$")

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Accept-Encoding": "gzip",
    "Origin": "https://www.metatft.com",
    "Referer": "https://www.metatft.com/",
}

DEFAULT_REGIONS = [
    "pro", "kr", "jp1", "tw2", "br1", "eun1", "euw1", "la2", "na1",
    "oc1", "sg2", "vn2", "ru", "tr1", "me1",
]

log = logging.getLogger("metatft_collector")


# ---------------------------------------------------------------- utilities

def now_utc() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def iso(ts: dt.datetime | None = None) -> str:
    return (ts or now_utc()).astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def iso_plus(seconds: float) -> str:
    return iso(now_utc() + dt.timedelta(seconds=seconds))


def parse_iso(s: str | None) -> dt.datetime | None:
    if not s:
        return None
    try:
        return dt.datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)
    except ValueError:
        return None


def age_seconds(s: str | None) -> float:
    t = parse_iso(s)
    if t is None:
        return float("inf")
    return (now_utc() - t).total_seconds()


def atomic_write_bytes(path: Path, data: bytes) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as fh:
        fh.write(data)
    os.replace(tmp, path)


def atomic_write_json(path: Path, obj) -> None:
    atomic_write_bytes(path, json.dumps(obj, ensure_ascii=False, indent=1).encode("utf-8"))


def load_json(path: Path, default):
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return default


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        h = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not h:
            return False
        code = ctypes.c_ulong()
        ok = ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code))
        ctypes.windll.kernel32.CloseHandle(h)
        return bool(ok) and code.value == STILL_ACTIVE
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


# ---------------------------------------------------------------- http

class HttpResult:
    def __init__(self, status: int, body: bytes = b"", headers=None, error: str | None = None):
        self.status = status
        self.body = body
        self.headers = headers or {}
        self.error = error


class HostLimiter:
    """Polite per-host pacing with adaptive slow-down after 429."""

    def __init__(self, base_delay: float):
        self.base_delay = base_delay
        self.delay = base_delay
        self.next_ok = 0.0
        self.blocked_until = 0.0
        self.last_success = 0.0

    def wait(self, stop_check) -> None:
        while True:
            now = time.time()
            target = max(self.next_ok, self.blocked_until)
            if now >= target or stop_check():
                return
            time.sleep(min(5.0, target - now))

    def done(self) -> None:
        self.next_ok = time.time() + self.delay * random.uniform(0.85, 1.25)

    def on_429(self, retry_after: float | None) -> float:
        self.delay = min(self.delay * 1.5, self.base_delay * 8)
        block = retry_after if retry_after else 600.0
        block = max(60.0, min(block, 3600.0))
        self.blocked_until = time.time() + block
        return block

    def on_success(self) -> None:
        self.last_success = time.time()
        # slowly relax back toward base delay
        if self.delay > self.base_delay:
            self.delay = max(self.base_delay, self.delay * 0.95)


def http_get(url: str, timeout: float = 40.0) -> HttpResult:
    req = urllib.request.Request(url, headers=HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = r.read()
            enc = (r.headers.get("Content-Encoding") or "").lower()
            if enc == "gzip":
                body = gzip.decompress(body)
            elif enc == "deflate":
                body = zlib.decompress(body)
            return HttpResult(r.status, body, dict(r.headers))
    except urllib.error.HTTPError as e:
        try:
            body = e.read()
        except Exception:
            body = b""
        return HttpResult(e.code, body, dict(e.headers or {}), error=str(e))
    except Exception as e:  # network errors, timeouts
        return HttpResult(0, b"", {}, error=f"{type(e).__name__}: {e}")


def retry_after_seconds(headers) -> float | None:
    for k, v in (headers or {}).items():
        if k.lower() == "retry-after":
            try:
                return float(v)
            except ValueError:
                return None
    return None


# ---------------------------------------------------------------- analysis

def _stage_list(d: dict) -> list:
    sd = d.get("stage_data")
    if isinstance(sd, str):
        try:
            sd = json.loads(sd)
        except Exception:
            return []
    return sd if isinstance(sd, list) else []


def analyze_match(d: dict) -> dict:
    stages = _stage_list(d)
    rounds = 0
    self_boards = 0
    opp_boards = 0
    matchup = 0
    battle = 0
    pvp = 0
    units_self = 0
    units_opp = 0
    last_stage = None
    for s in stages:
        if not isinstance(s, dict):
            continue
        rounds += 1
        mi = s.get("match_info") or {}
        rt = mi.get("round_type") or {}
        if rt.get("stage"):
            last_stage = rt.get("stage")
        if rt.get("type") == "PVP":
            pvp += 1
        b = s.get("board") or {}
        bp = b.get("board_pieces") or {}
        ob = b.get("opponent_board_pieces") or {}
        if bp:
            self_boards += 1
            units_self += len(bp)
        if ob:
            opp_boards += 1
            units_opp += len(ob)
        mb = s.get("matchup_boards") or {}
        if isinstance(mb, dict) and (mb.get("player_board") or mb.get("opponent_board")):
            matchup += 1
        bs = mi.get("battle_stats")
        if bs:
            try:
                parsed = json.loads(bs) if isinstance(bs, str) else bs
            except Exception:
                parsed = None
            if parsed:
                battle += 1
    return {
        "inner_uuid": d.get("uuid"),
        "ow_match_id": d.get("match_id"),
        "set": d.get("set") or d.get("tft_set_core_name"),
        "server": d.get("server"),
        "queue_id": d.get("queue_id"),
        "match_datetime_ms": d.get("datetime"),
        "summoner_name": d.get("summoner_name"),
        "tagline": d.get("tagline"),
        "summoner_tier": d.get("summoner_tier"),
        "rounds": rounds,
        "pvp_rounds": pvp,
        "last_stage": last_stage,
        "rounds_with_self_board": self_boards,
        "rounds_with_opponent_board": opp_boards,
        "rounds_with_matchup_boards": matchup,
        "rounds_with_battle_stats": battle,
        "self_board_units": units_self,
        "opponent_board_units": units_opp,
        "has_boards": bool(self_boards or opp_boards or matchup),
        "has_battle_stats": bool(battle),
    }


# ---------------------------------------------------------------- collector

class Collector:
    def __init__(self, args):
        self.args = args
        self.data = Path(args.data_dir)
        self.raw = self.data / "raw"
        self.state_dir = self.data / "state"
        self.logs = self.data / "logs"
        for p in (self.raw, self.state_dir, self.logs):
            p.mkdir(parents=True, exist_ok=True)
        self.players_path = self.state_dir / "players.json"
        self.matches_path = self.state_dir / "matches.json"
        self.status_path = self.state_dir / "status.json"
        self.index_path = self.data / "index.jsonl"
        self.stop_path = self.data / "STOP"
        self.lock_path = self.state_dir / "collector.lock"
        self.players: dict = load_json(self.players_path, {})
        self.matches: dict = load_json(self.matches_path, {})
        self.api_lim = HostLimiter(args.api_delay)
        self.m3_lim = HostLimiter(args.match_delay)
        self.last_ladder_refresh = 0.0
        self.session_started = iso()
        self.counters = {
            "profiles_fetched": 0,
            "matches_downloaded": 0,
            "matches_failed": 0,
            "http_429": 0,
            "http_403_missing": 0,
        }
        self.dirty = False
        self.last_save = time.time()
        self.downloads_since_profile = 0

    # ---- lifecycle
    def stop_requested(self) -> bool:
        return self.stop_path.exists()

    def acquire_lock(self) -> bool:
        if self.lock_path.exists():
            info = load_json(self.lock_path, {})
            pid = int(info.get("pid") or 0)
            if pid != os.getpid() and pid_alive(pid):
                log.error("another collector is running (pid %s); exiting", pid)
                return False
        atomic_write_json(self.lock_path, {"pid": os.getpid(), "started_at": iso()})
        return True

    def release_lock(self) -> None:
        info = load_json(self.lock_path, {})
        if int(info.get("pid") or 0) == os.getpid():
            try:
                self.lock_path.unlink()
            except OSError:
                pass

    def save_state(self, force: bool = False) -> None:
        if not self.dirty and not force:
            return
        if not force and time.time() - self.last_save < 20:
            return
        atomic_write_json(self.players_path, self.players)
        atomic_write_json(self.matches_path, self.matches)
        self.write_index()
        self.dirty = False
        self.last_save = time.time()

    def write_index(self) -> None:
        lines = []
        for uuid, m in sorted(self.matches.items(), key=lambda kv: kv[1].get("fetched_at") or ""):
            if m.get("status") != "ok":
                continue
            src = m.get("sources") or []
            first = src[0] if src else {}
            rec = {
                "uuid": uuid,
                "riot_id": first.get("riot_id"),
                "region": first.get("region"),
                "sources": src,
                "fetched_at": m.get("fetched_at"),
                "has_boards": m.get("has_boards", False),
                "has_battle_stats": m.get("has_battle_stats", False),
                "set": m.get("set"),
                "server": m.get("server"),
                "match_datetime_ms": m.get("match_datetime_ms"),
                "rounds": m.get("rounds"),
                "pvp_rounds": m.get("pvp_rounds"),
                "rounds_with_self_board": m.get("rounds_with_self_board"),
                "rounds_with_opponent_board": m.get("rounds_with_opponent_board"),
                "rounds_with_battle_stats": m.get("rounds_with_battle_stats"),
                "ow_match_id": m.get("ow_match_id"),
                "bytes": m.get("bytes"),
                "file": f"raw/{uuid}.json",
            }
            lines.append(json.dumps(rec, ensure_ascii=False))
        atomic_write_bytes(self.index_path, ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8"))

    def write_status(self, phase: str) -> None:
        ok = [m for m in self.matches.values() if m.get("status") == "ok"]
        st = {
            "pid": os.getpid(),
            "phase": phase,
            "session_started": self.session_started,
            "updated_at": iso(),
            "players_known": len(self.players),
            "players_profiled": sum(1 for p in self.players.values() if p.get("last_profile_at")),
            "matches_known": len(self.matches),
            "matches_stored": len(ok),
            "matches_with_boards": sum(1 for m in ok if m.get("has_boards")),
            "matches_with_battle_stats": sum(1 for m in ok if m.get("has_battle_stats")),
            "matches_pending": sum(1 for m in self.matches.values() if m.get("status") == "pending"),
            "matches_missing_403": sum(1 for m in self.matches.values() if m.get("status") == "missing"),
            "session_counters": self.counters,
            "api_delay_s": round(self.api_lim.delay, 2),
            "match_delay_s": round(self.m3_lim.delay, 2),
            "m3_blocked_for_s": max(0, int(self.m3_lim.blocked_until - time.time())),
        }
        atomic_write_json(self.status_path, st)

    # ---- discovery: leaderboards
    def refresh_ladders(self) -> None:
        regions = [r.strip() for r in self.args.regions.split(",") if r.strip()]
        new_players = 0
        for region in regions:
            if self.stop_requested():
                return
            self.api_lim.wait(self.stop_requested)
            res = http_get(LB_URL.format(region=region))
            self.api_lim.done()
            if res.status == 429:
                self.counters["http_429"] += 1
                blk = self.api_lim.on_429(retry_after_seconds(res.headers))
                log.warning("ladder %s 429; api host paused %.0fs", region, blk)
                continue
            if res.status != 200:
                log.warning("ladder %s HTTP %s %s", region, res.status, res.error)
                continue
            self.api_lim.on_success()
            try:
                d = json.loads(res.body)
            except Exception as e:
                log.warning("ladder %s bad json: %s", region, e)
                continue
            rows = d.get("data") or []
            flagged = 0
            for p in rows:
                if not (p.get("stats") or {}).get("appMatches"):
                    continue
                riot_id = p.get("riot_id")
                reg = (p.get("summoner_region") or region).lower()
                if not riot_id or "#" not in riot_id:
                    continue
                flagged += 1
                key = f"{reg}|{riot_id}"
                ent = self.players.get(key)
                if ent is None:
                    self.players[key] = {
                        "riot_id": riot_id,
                        "region": reg,
                        "player_id": p.get("player_id"),
                        "rating": p.get("rating"),
                        "sources": [f"ladder:{region}"],
                        "discovered_at": iso(),
                        "last_profile_at": None,
                        "profile_failures": 0,
                    }
                    new_players += 1
                    self.dirty = True
                else:
                    ent["rating"] = p.get("rating") or ent.get("rating")
                    if f"ladder:{region}" not in ent.setdefault("sources", []):
                        ent["sources"].append(f"ladder:{region}")
            log.info("ladder %s: %d rows, %d app-flagged", region, len(rows), flagged)
        log.info("ladder refresh done: %d new app players (total known %d)", new_players, len(self.players))
        self.last_ladder_refresh = time.time()

    # ---- discovery: profiles
    def pick_player_to_profile(self):
        best = None
        best_age = -1.0
        for key, p in self.players.items():
            if p.get("profile_failures", 0) >= 5 and age_seconds(p.get("last_profile_attempt")) < 6 * 3600:
                continue
            a = age_seconds(p.get("last_profile_at"))
            if p.get("last_profile_at") and a < self.args.profile_refresh_hours * 3600:
                continue
            if a > best_age:
                best_age = a
                best = key
        return best

    def profile_player(self, key: str) -> None:
        p = self.players[key]
        riot_id = p["riot_id"]
        name, _, tag = riot_id.rpartition("#")
        url = PROFILE_URL.format(
            region=p["region"],
            name=urllib.parse.quote(name, safe=""),
            tag=urllib.parse.quote(tag, safe=""),
        )
        self.api_lim.wait(self.stop_requested)
        res = http_get(url)
        self.api_lim.done()
        p["last_profile_attempt"] = iso()
        if res.status == 429:
            self.counters["http_429"] += 1
            blk = self.api_lim.on_429(retry_after_seconds(res.headers))
            log.warning("profile 429; api host paused %.0fs", blk)
            return
        if res.status != 200:
            p["profile_failures"] = p.get("profile_failures", 0) + 1
            log.warning("profile %s HTTP %s %s", key, res.status, res.error)
            self.dirty = True
            return
        try:
            d = json.loads(res.body)
        except Exception as e:
            p["profile_failures"] = p.get("profile_failures", 0) + 1
            log.warning("profile %s bad json: %s", key, e)
            return
        self.api_lim.on_success()
        self.counters["profiles_fetched"] += 1
        p["profile_failures"] = 0
        p["last_profile_at"] = iso()
        am = d.get("app_matches") or []
        p["app_match_count"] = len(am)
        added = 0
        for m in am:
            uuid = str(m.get("uuid") or "")
            if not UUID_RE.match(uuid):
                mu = str(m.get("match_data_url") or "")
                uuid = mu.rsplit("/", 1)[-1].replace(".json", "")
            if not UUID_RE.match(uuid):
                continue
            ent = self.matches.get(uuid)
            src = {"riot_id": riot_id, "region": p["region"]}
            if ent is None:
                ent = {
                    "status": "pending",
                    "sources": [src],
                    "created_timestamp": m.get("created_timestamp"),
                    "match_id_ow": m.get("match_id_ow"),
                    "discovered_at": iso(),
                    "attempts": 0,
                }
                self.matches[uuid] = ent
                added += 1
            elif src not in ent.setdefault("sources", []):
                ent["sources"].append(src)
        self.dirty = True
        log.info("profile %s: %d app matches (%d new)", key, len(am), added)

    # ---- download
    def reconcile_raw_dir(self) -> None:
        """Index any raw files that exist on disk but are not marked ok in state."""
        fixed = 0
        for fp in self.raw.glob("*.json"):
            uuid = fp.stem
            ent = self.matches.get(uuid)
            if ent is not None and ent.get("status") == "ok":
                continue
            try:
                d = json.loads(fp.read_text(encoding="utf-8"))
            except Exception:
                continue
            a = analyze_match(d)
            if ent is None:
                ent = {"sources": [], "discovered_at": iso(), "attempts": 0}
                self.matches[uuid] = ent
            ent.update(a)
            ent["status"] = "ok"
            ent["bytes"] = fp.stat().st_size
            ent.setdefault("fetched_at", iso(dt.datetime.fromtimestamp(fp.stat().st_mtime, dt.timezone.utc)))
            fixed += 1
        if fixed:
            log.info("reconciled %d existing raw files into state", fixed)
            self.dirty = True

    def reconcile_one(self, uuid: str, fp: Path) -> None:
        try:
            d = json.loads(fp.read_text(encoding="utf-8"))
        except Exception:
            return
        ent = self.matches.setdefault(uuid, {"sources": [], "discovered_at": iso(), "attempts": 0})
        ent.update(analyze_match(d))
        ent["status"] = "ok"
        ent["bytes"] = fp.stat().st_size
        ent.setdefault("fetched_at", iso(dt.datetime.fromtimestamp(fp.stat().st_mtime, dt.timezone.utc)))
        self.dirty = True

    def pick_match_to_download(self):
        best = None
        best_key = None
        for uuid, m in self.matches.items():
            st = m.get("status")
            if st == "ok":
                continue
            if (self.raw / f"{uuid}.json").exists():
                self.reconcile_one(uuid, self.raw / f"{uuid}.json")
                continue
            if st == "missing":
                # re-check missing files at most once a day, max 3 times
                if m.get("missing_checks", 0) >= 3 or age_seconds(m.get("last_attempt_at")) < 24 * 3600:
                    continue
            if st == "error" and age_seconds(m.get("last_attempt_at")) < min(3600, 60 * (2 ** m.get("attempts", 1))):
                continue
            # newest created first
            k = int(m.get("created_timestamp") or 0)
            if best is None or k > best_key:
                best, best_key = uuid, k
        return best

    def download_match(self, uuid: str) -> None:
        m = self.matches[uuid]
        self.m3_lim.wait(self.stop_requested)
        res = http_get(MATCH_URL.format(uuid=uuid))
        self.m3_lim.done()
        m["last_attempt_at"] = iso()
        m["attempts"] = m.get("attempts", 0) + 1
        self.dirty = True
        if res.status == 200:
            try:
                d = json.loads(res.body)
            except Exception as e:
                m["status"] = "error"
                m["last_error"] = f"bad json: {e}"
                self.counters["matches_failed"] += 1
                return
            self.m3_lim.on_success()
            atomic_write_bytes(self.raw / f"{uuid}.json", res.body)
            a = analyze_match(d)
            m.update(a)
            m["status"] = "ok"
            m["fetched_at"] = iso()
            m["bytes"] = len(res.body)
            m.pop("last_error", None)
            self.counters["matches_downloaded"] += 1
            log.info(
                "stored %s rounds=%s self_boards=%s opp_boards=%s battle_stats=%s src=%s",
                uuid, a["rounds"], a["rounds_with_self_board"], a["rounds_with_opponent_board"],
                a["rounds_with_battle_stats"], (m.get("sources") or [{}])[0].get("riot_id"),
            )
            return
        if res.status == 429:
            self.counters["http_429"] += 1
            blk = self.m3_lim.on_429(retry_after_seconds(res.headers))
            m["attempts"] -= 1
            log.warning("matches3 429; paused %.0fs", blk)
            return
        if res.status in (403, 404):
            # S3-style AccessDenied for absent objects. Could also be a host-wide block:
            # if no matches3 success for a while, back off instead of marking missing.
            if self.m3_lim.last_success and time.time() - self.m3_lim.last_success > 1800:
                self.m3_lim.blocked_until = time.time() + 900
                log.warning("matches3 %s and no success for 30min; pausing 15min", res.status)
                return
            m["status"] = "missing"
            m["missing_checks"] = m.get("missing_checks", 0) + 1
            m["last_error"] = f"HTTP {res.status}"
            self.counters["http_403_missing"] += 1
            log.info("match %s not available (HTTP %s)", uuid, res.status)
            return
        m["status"] = "error"
        m["last_error"] = f"HTTP {res.status} {res.error or ''}".strip()
        self.counters["matches_failed"] += 1
        log.warning("match %s HTTP %s %s", uuid, res.status, res.error)

    # ---- main loop
    def run(self) -> None:
        if not self.acquire_lock():
            return
        try:
            self.reconcile_raw_dir()
            deadline = time.time() + self.args.max_hours * 3600 if self.args.max_hours > 0 else None
            last_status_log = 0.0
            while not self.stop_requested():
                if deadline and time.time() > deadline:
                    log.info("max hours reached; stopping")
                    break
                did = False
                phase = "idle"

                if time.time() - self.last_ladder_refresh > self.args.ladder_refresh_hours * 3600:
                    phase = "ladders"
                    self.refresh_ladders()
                    did = True

                # interleave: prefer downloads when pending, but keep profiling
                uuid = None
                if time.time() >= self.m3_lim.blocked_until:
                    uuid = self.pick_match_to_download()
                pkey = None
                if time.time() >= self.api_lim.blocked_until:
                    pkey = self.pick_player_to_profile()

                # Interleave downloads and profile discovery: after `profile_every`
                # downloads, spend one step profiling a player (if any is due).
                want_profile = pkey is not None and (
                    uuid is None or self.downloads_since_profile >= self.args.profile_every
                )
                if want_profile:
                    phase = "profile"
                    self.profile_player(pkey)
                    self.downloads_since_profile = 0
                    did = True
                elif uuid is not None:
                    phase = "download"
                    self.download_match(uuid)
                    self.downloads_since_profile += 1
                    did = True

                self.save_state()
                self.write_status(phase if did else "idle")
                if time.time() - last_status_log > 600:
                    ok = sum(1 for m in self.matches.values() if m.get("status") == "ok")
                    wb = sum(1 for m in self.matches.values() if m.get("status") == "ok" and m.get("has_boards"))
                    log.info("status: players=%d matches_known=%d stored=%d with_boards=%d",
                             len(self.players), len(self.matches), ok, wb)
                    last_status_log = time.time()
                if not did:
                    # nothing to do: sleep, but wake for stop file
                    for _ in range(int(self.args.idle_sleep)):
                        if self.stop_requested():
                            break
                        time.sleep(1)
                if self.args.once and not did:
                    break
        finally:
            self.save_state(force=True)
            self.write_status("stopped")
            self.release_lock()
            log.info("collector stopped")


def setup_logging(log_dir: Path) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    fh = logging.handlers.RotatingFileHandler(
        log_dir / "collector.log", maxBytes=5_000_000, backupCount=5, encoding="utf-8"
    )
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    log.setLevel(logging.INFO)
    log.addHandler(fh)
    log.addHandler(sh)


def default_data_dir() -> str:
    if os.name == "nt":
        return r"E:\TFT\data\metatft_positions"
    return "/workspace/metatft_positions"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=default_data_dir())
    ap.add_argument("--regions", default=",".join(DEFAULT_REGIONS))
    ap.add_argument("--api-delay", type=float, default=4.0, help="seconds between api.metatft.com requests")
    ap.add_argument("--match-delay", type=float, default=6.0, help="seconds between matches3 downloads")
    ap.add_argument("--ladder-refresh-hours", type=float, default=6.0)
    ap.add_argument("--profile-every", type=int, default=3, help="downloads between profile refreshes")
    ap.add_argument("--profile-refresh-hours", type=float, default=3.0)
    ap.add_argument("--idle-sleep", type=float, default=300.0)
    ap.add_argument("--max-hours", type=float, default=0.0, help="0 = run until STOP file")
    ap.add_argument("--once", action="store_true", help="exit when no work remains")
    args = ap.parse_args()
    setup_logging(Path(args.data_dir) / "logs")
    log.info("starting collector pid=%s data=%s", os.getpid(), args.data_dir)
    Collector(args).run()


if __name__ == "__main__":
    main()
