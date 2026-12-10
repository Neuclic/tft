"""Pure-stdlib `ThreadingHTTPServer` for the AutoTFT Live Full-Game AI Web Spectator.

Serves:
- Static frontend assets (`/`, `/index.html`, `/style.css`, `/app.js`) from `tools/web-spectator/`
- Champion portrait assets (`/portraits/<file>`) from `tools/web-replay/assets/portraits/`
- REST API endpoints:
  - `GET  /api/metadata` (includes M5 `policies` & `default_policy`)
  - `POST /api/session/new` (`{seed?: int, use_online_search?: bool, policy?: str, checkpoint_path?: str}`)
  - `GET  /api/session/{id}/status` (includes `policy`, `policy_label`, `policy_kind`, `model_id`, `vocab_hash`, `neural_stats`)
  - `GET  /api/session/{id}/events?since=N&limit=200`
  - `GET  /api/session/{id}/combat/{combat_idx}`

Runnable via:
    python E:\\TFT\\tools\\web-spectator\\server.py --host 127.0.0.1 --port 8765
"""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import re
import sys
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from spectator_engine import (  # noqa: E402
    DEFAULT_CHECKPOINTS_DIR,
    DEFAULT_S19_DATA_DIR,
    PORTRAITS_DIR,
    WEB_REPLAY_DIR,
    SpectatorSessionManager,
    get_cached_search_adapter,
    load_spectator_metadata,
    warm_default_neural_policy,
)

_RE_STATUS = re.compile(r"^/api/session/([A-Za-z0-9_-]+)/status$")
_RE_EVENTS = re.compile(r"^/api/session/([A-Za-z0-9_-]+)/events$")
_RE_COMBAT = re.compile(r"^/api/session/([A-Za-z0-9_-]+)/combat/(\d+)$")

_STATIC_MIME: dict[str, str] = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".svg": "image/svg+xml",
    ".ico": "image/x-icon",
}


class SpectatorHTTPServer(ThreadingHTTPServer):
    """`ThreadingHTTPServer` holding shared session manager, metadata, and static directories."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        data_dir: str | Path = DEFAULT_S19_DATA_DIR,
        static_dir: str | Path = THIS_DIR,
        portraits_dir: str | Path = PORTRAITS_DIR,
        checkpoints_dir: str | Path = DEFAULT_CHECKPOINTS_DIR,
        max_sessions: int = 8,
        quiet: bool = False,
    ) -> None:
        self.data_dir = Path(data_dir).resolve()
        self.static_dir = Path(static_dir).resolve()
        self.portraits_dir = Path(portraits_dir).resolve()
        self.checkpoints_dir = Path(checkpoints_dir).resolve()
        self.quiet = bool(quiet)
        self.metadata = load_spectator_metadata(
            self.data_dir,
            self.portraits_dir,
            self.checkpoints_dir,
        )
        self.metadata_bytes = json.dumps(self.metadata, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self.session_manager = SpectatorSessionManager(
            data_dir=self.data_dir,
            max_sessions=max_sessions,
            checkpoints_dir=self.checkpoints_dir,
        )
        super().__init__(server_address, SpectatorRequestHandler)


class SpectatorRequestHandler(BaseHTTPRequestHandler):
    """HTTP request router for static files, portraits, and live spectator REST endpoints."""

    server: SpectatorHTTPServer  # type: ignore[assignment]
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        if not self.server.quiet:
            super().log_message(format, *args)

    def _send_bytes(
        self,
        body: bytes,
        status: int = HTTPStatus.OK,
        content_type: str = "application/json; charset=utf-8",
        cache_control: str = "no-store",
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache_control)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _send_json(self, obj: Any, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self._send_bytes(body, status=status, content_type="application/json; charset=utf-8")

    def _send_error_json(self, status: int, message: str) -> None:
        self._send_json({"error": message}, status=status)

    def _serve_file(self, base_dir: Path, rel_name: str, cache_control: str) -> None:
        clean_name = unquote(rel_name).lstrip("/")
        if not clean_name or ".." in Path(clean_name).parts:
            self._send_error_json(HTTPStatus.FORBIDDEN, "invalid path")
            return
        try:
            target = (base_dir / clean_name).resolve()
            target.relative_to(base_dir)
        except Exception:
            self._send_error_json(HTTPStatus.FORBIDDEN, "path outside static root")
            return
        if not target.is_file():
            self._send_error_json(HTTPStatus.NOT_FOUND, f"file not found: {clean_name}")
            return
        mime = _STATIC_MIME.get(target.suffix.lower())
        if mime is None:
            guessed, _ = mimetypes.guess_type(str(target))
            mime = guessed or "application/octet-stream"
        data = target.read_bytes()
        self._send_bytes(data, status=HTTPStatus.OK, content_type=mime, cache_control=cache_control)

    def do_OPTIONS(self) -> None:  # noqa: N802
        self._send_bytes(b"", status=HTTPStatus.NO_CONTENT, content_type="text/plain")

    def do_HEAD(self) -> None:  # noqa: N802
        self.do_GET()

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path

        # 1. REST API
        if path == "/api/metadata":
            self._send_bytes(
                self.server.metadata_bytes,
                status=HTTPStatus.OK,
                content_type="application/json; charset=utf-8",
                cache_control="public, max-age=300",
            )
            return

        if path == "/api/sessions":
            self._send_json({"sessions": self.server.session_manager.list_sessions()})
            return

        m_status = _RE_STATUS.match(path)
        if m_status:
            sess = self.server.session_manager.get_session(m_status.group(1))
            if sess is None:
                self._send_error_json(HTTPStatus.NOT_FOUND, "session not found")
                return
            self._send_json(sess.status_dict())
            return

        m_events = _RE_EVENTS.match(path)
        if m_events:
            sess = self.server.session_manager.get_session(m_events.group(1))
            if sess is None:
                self._send_error_json(HTTPStatus.NOT_FOUND, "session not found")
                return
            qs = parse_qs(parsed.query)
            try:
                since = int(qs.get("since", ["0"])[0])
                limit = int(qs.get("limit", ["200"])[0])
            except ValueError:
                self._send_error_json(HTTPStatus.BAD_REQUEST, "invalid since/limit query parameter")
                return
            self._send_json(sess.get_events(since=since, limit=limit))
            return

        m_combat = _RE_COMBAT.match(path)
        if m_combat:
            sess = self.server.session_manager.get_session(m_combat.group(1))
            if sess is None:
                self._send_error_json(HTTPStatus.NOT_FOUND, "session not found")
                return
            combat_idx = int(m_combat.group(2))
            replay_json = sess.get_combat_replay_json(combat_idx)
            if replay_json is None:
                self._send_error_json(HTTPStatus.NOT_FOUND, f"combat replay {combat_idx} not found")
                return
            self._send_bytes(
                replay_json.encode("utf-8"),
                status=HTTPStatus.OK,
                content_type="application/json; charset=utf-8",
                cache_control="public, max-age=600",
            )
            return

        # 2. Champion portraits from tools/web-replay/assets/portraits/
        if path.startswith("/portraits/"):
            rel = path[len("/portraits/") :]
            self._serve_file(self.server.portraits_dir, rel, cache_control="public, max-age=3600")
            return

        # 2b. Comparative replay bundles under tools/web-spectator/replays/
        if path.startswith("/replays/"):
            rel = path[len("/replays/") :]
            self._serve_file(self.server.static_dir / "replays", rel, cache_control="no-cache")
            return

        # 2c. Full 2D Hex Combat Replay Debugger under tools/web-replay/
        if path == "/web-replay" or path == "/web-replay/":
            self._serve_file(WEB_REPLAY_DIR, "index.html", cache_control="no-cache")
            return
        if path.startswith("/web-replay/"):
            rel = path[len("/web-replay/") :]
            self._serve_file(WEB_REPLAY_DIR, rel, cache_control="no-cache")
            return

        # 3. Frontend static assets (/, /index.html, /style.css, /app.js)
        if path in ("/", "/index.html"):
            self._serve_file(self.server.static_dir, "index.html", cache_control="no-cache")
            return
        if path in ("/style.css", "/app.js"):
            self._serve_file(self.server.static_dir, path.lstrip("/"), cache_control="no-cache")
            return
        if path == "/favicon.ico":
            fav = self.server.static_dir / "favicon.ico"
            if fav.is_file():
                self._serve_file(self.server.static_dir, "favicon.ico", cache_control="public, max-age=3600")
            else:
                self._send_bytes(b"", status=HTTPStatus.NO_CONTENT, content_type="image/x-icon")
            return

        self._send_error_json(HTTPStatus.NOT_FOUND, f"unknown endpoint: {path}")

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path != "/api/session/new":
            self._send_error_json(HTTPStatus.NOT_FOUND, f"unknown POST endpoint: {parsed.path}")
            return

        raw_len = int(self.headers.get("Content-Length", "0") or "0")
        if raw_len > 1_048_576:
            self._send_error_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "request body too large")
            return
        raw_body = self.rfile.read(raw_len) if raw_len > 0 else b"{}"
        try:
            payload = json.loads(raw_body.decode("utf-8")) if raw_body.strip() else {}
            if not isinstance(payload, dict):
                raise ValueError("JSON body must be an object")
        except Exception as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, f"invalid JSON body: {exc}")
            return

        seed_raw = payload.get("seed")
        try:
            seed = int(seed_raw) if seed_raw is not None else None
        except (TypeError, ValueError):
            self._send_error_json(HTTPStatus.BAD_REQUEST, "seed must be an integer")
            return

        use_online_search = bool(payload.get("use_online_search", True))
        policy_raw = payload.get("policy")
        policy = str(policy_raw) if (policy_raw is not None and str(policy_raw).strip()) else None
        ckpt_raw = payload.get("checkpoint_path")
        checkpoint_path = str(ckpt_raw) if (ckpt_raw is not None and str(ckpt_raw).strip()) else None

        try:
            sess = self.server.session_manager.create_session(
                seed=seed,
                use_online_search=use_online_search,
                policy=policy,
                checkpoint_path=checkpoint_path,
            )
        except (ValueError, FileNotFoundError) as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
            return

        st = sess.status_dict()
        self._send_json(
            {
                "session_id": st["session_id"],
                "seed": st["seed"],
                "use_online_search": st["use_online_search"],
                "policy": st["policy"],
                "policy_label": st["policy_label"],
                "policy_kind": st["policy_kind"],
                "model_id": st["model_id"],
                "status": st["status"],
                "total_events": st["total_events"],
                "latest_seq": st["latest_seq"],
            },
            status=HTTPStatus.OK,
        )


def create_spectator_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    data_dir: str | Path = DEFAULT_S19_DATA_DIR,
    static_dir: str | Path = THIS_DIR,
    portraits_dir: str | Path = PORTRAITS_DIR,
    checkpoints_dir: str | Path = DEFAULT_CHECKPOINTS_DIR,
    max_sessions: int = 8,
    warm_solver: bool = True,
    quiet: bool = False,
) -> SpectatorHTTPServer:
    """Create and optionally pre-warm a `SpectatorHTTPServer` (Rust solver + default M5 model)."""
    if warm_solver:
        get_cached_search_adapter(data_dir)
        warm_default_neural_policy(data_dir=data_dir, checkpoints_dir=checkpoints_dir)
    return SpectatorHTTPServer(
        (host, int(port)),
        data_dir=data_dir,
        static_dir=static_dir,
        portraits_dir=portraits_dir,
        checkpoints_dir=checkpoints_dir,
        max_sessions=max_sessions,
        quiet=quiet,
    )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="python tools/web-spectator/server.py",
        description="AutoTFT Full-Game Live AI Web Spectator HTTP Server",
    )
    p.add_argument("--host", type=str, default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    p.add_argument("--data-dir", type=str, default=str(DEFAULT_S19_DATA_DIR), help="Path to S19 data pack")
    p.add_argument(
        "--checkpoints-dir",
        type=str,
        default=str(DEFAULT_CHECKPOINTS_DIR),
        help="Path to M5 EntityTransformer checkpoints directory",
    )
    p.add_argument("--max-sessions", type=int, default=8, help="Max LRU sessions kept in memory")
    p.add_argument("--quiet", action="store_true", help="Suppress per-request access logs")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    srv = create_spectator_server(
        host=args.host,
        port=args.port,
        data_dir=args.data_dir,
        checkpoints_dir=args.checkpoints_dir,
        max_sessions=args.max_sessions,
        warm_solver=True,
        quiet=args.quiet,
    )
    host, port = srv.server_address[:2]
    print(
        f"[AutoTFT Web Spectator] Serving S19 ({srv.metadata['patch']}, "
        f"default_policy={srv.metadata['default_policy']}) at http://{host}:{port}/"
    )
    print("[AutoTFT Web Spectator] Press Ctrl+C to stop.")
    try:
        srv.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        print("\n[AutoTFT Web Spectator] Shutting down...")
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
