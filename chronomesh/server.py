"""Zero-dependency HTTP API, MCP `/mcp` bridge, and Web UI dashboard server."""

from __future__ import annotations

import json
import math
import mimetypes
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
from urllib.parse import parse_qs, urlparse

from .benchmark import run_benchmark
from .demo_scenarios import DEMO_DATAPACK_ID, REPLAY_SESSIONS, seed_demo_scenario
from .mcp_server import ChronoMeshMCPServer
from .meko_adapter import MekoContextAdapter
from .store import ChronoMeshStore

WEB_DIR = Path(__file__).resolve().parent / "web"


class ChronoMeshAppContext:
    """Shared runtime state injected into the HTTP request handler."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        *,
        meko_mode: str = "offline-deterministic",
        meko_base_url: Optional[str] = None,
        meko_api_key: Optional[str] = None,
        seed_demo: bool = True,
    ) -> None:
        self.store = ChronoMeshStore(db_path)
        self.adapter = MekoContextAdapter(
            self.store,
            mode=meko_mode,
            base_url=meko_base_url,
            api_key=meko_api_key,
        )
        self.mcp = ChronoMeshMCPServer(self.adapter)
        self.cached_benchmark: Optional[Dict[str, Any]] = None
        self.last_replay: Optional[Dict[str, Any]] = None
        if seed_demo:
            self.last_replay = seed_demo_scenario(self.store, up_to_session=len(REPLAY_SESSIONS))
            self.cached_benchmark = run_benchmark()


SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
    "Content-Security-Policy": (
        "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
        "img-src 'self' data:; connect-src 'self'; object-src 'none'; "
        "frame-ancestors 'none'; base-uri 'self'"
    ),
}


def make_handler(ctx: ChronoMeshAppContext):
    class ChronoMeshRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            # Quiet structured server logging (suppress verbose per-request stderr noise)
            return

        def _apply_security_headers(self) -> None:
            for k, v in SECURITY_HEADERS.items():
                self.send_header(k, v)

        def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self._apply_security_headers()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_static(self, rel_path: str) -> None:
            safe_name = rel_path.lstrip("/") or "index.html"
            if "\x00" in safe_name or ".." in safe_name or "/" in safe_name or "\\" in safe_name:
                self._send_json({"error": "Invalid static asset path"}, HTTPStatus.BAD_REQUEST)
                return
            web_root = WEB_DIR.resolve()
            asset = (web_root / safe_name).resolve()
            if web_root not in asset.parents or not asset.is_file():
                self._send_json({"error": "Asset not found"}, HTTPStatus.NOT_FOUND)
                return
            mime, _ = mimetypes.guess_type(str(asset))
            data = asset.read_bytes()
            self.send_response(HTTPStatus.OK)
            self._apply_security_headers()
            self.send_header("Content-Type", f"{mime or 'application/octet-stream'}; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(data)

        def _read_json_body(self) -> Any:
            raw_len = self.headers.get("Content-Length", "0") or "0"
            length = int(raw_len)
            if length < 0:
                raise ValueError("Invalid Content-Length")
            if length == 0:
                return {}
            if length > 2_000_000:
                raise ValueError("Payload too large")
            raw = self.rfile.read(length).decode("utf-8")
            return json.loads(raw) if raw.strip() else {}

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)

            if path in ("/", "/index.html", "/styles.css", "/app.js"):
                self._send_static("index.html" if path == "/" else path)
                return

            if path == "/api/health":
                self._send_json({"ok": True, "service": "chronomesh", "version": "1.0.0"})
                return

            if path == "/api/status":
                self._send_json(
                    {
                        "service": "chronomesh",
                        "version": "1.0.0",
                        "meko": ctx.adapter.status(),
                        "default_datapack": DEMO_DATAPACK_ID,
                        "total_replay_sessions": len(REPLAY_SESSIONS),
                    }
                )
                return

            if path == "/api/datapacks":
                self._send_json(ctx.adapter.list_datapacks())
                return

            if path == "/api/graph":
                dp_id = qs.get("datapack_id", [DEMO_DATAPACK_ID])[0]
                snap = ctx.store.get_graph_snapshot(dp_id)
                snap["meko"] = ctx.adapter.status()
                snap["timeline"] = (ctx.last_replay or {}).get("timeline", [])
                self._send_json(snap)
                return

            if path == "/api/benchmark":
                refresh = qs.get("refresh", ["0"])[0] == "1"
                if refresh or ctx.cached_benchmark is None:
                    ctx.cached_benchmark = run_benchmark()
                self._send_json(ctx.cached_benchmark)
                return

            if path == "/api/audit/verify":
                dp_id = qs.get("datapack_id", [DEMO_DATAPACK_ID])[0]
                self._send_json(ctx.store.verify_audit_chain(dp_id))
                return

            self._send_json({"error": f"Unknown route: {path}"}, HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            try:
                body = self._read_json_body()
            except Exception as exc:
                self._send_json({"error": f"Invalid JSON: {exc}"}, HTTPStatus.BAD_REQUEST)
                return

            try:
                if path == "/mcp":
                    if not isinstance(body, dict):
                        self._send_json({"error": "MCP request body must be a JSON object"}, HTTPStatus.BAD_REQUEST)
                        return
                    resp = ctx.mcp.handle_rpc(body)
                    self._send_json(resp)
                    return

                if not isinstance(body, dict):
                    self._send_json({"error": "Request body must be a JSON object"}, HTTPStatus.BAD_REQUEST)
                    return

                if path == "/api/meko/config":
                    st = ctx.adapter.configure(
                        mode=body.get("mode"),
                        base_url=body.get("base_url"),
                        api_key=body.get("api_key"),
                    )
                    ping = ctx.adapter.ping_meko()
                    self._send_json({"status": st, "ping": ping})
                    return

                if path == "/api/datapacks":
                    res = ctx.adapter.create_datapack(
                        name=body["name"],
                        description=body.get("description", ""),
                        datapack_id=body.get("datapack_id"),
                        tags=body.get("tags"),
                    )
                    self._send_json(res, HTTPStatus.CREATED)
                    return

                if path == "/api/memories":
                    dp_id = body.get("datapack_id", DEMO_DATAPACK_ID)
                    content = (body.get("content") or "").strip()
                    if not content:
                        self._send_json({"error": "content is required"}, HTTPStatus.BAD_REQUEST)
                        return
                    raw_imp = float(body.get("importance", 0.85))
                    if not math.isfinite(raw_imp):
                        self._send_json({"error": "importance must be finite"}, HTTPStatus.BAD_REQUEST)
                        return
                    importance = max(0.0, min(1.0, raw_imp))
                    res = ctx.adapter.add_memory(
                        datapack_id=dp_id,
                        content=content,
                        memory_type=body.get("memory_type", "semantic"),
                        agent_id=body.get("agent_id", "cursor-backend"),
                        session_id=body.get("session_id", "S-Live-Interactive"),
                        fact_key=body.get("fact_key") or None,
                        fact_value=body.get("fact_value") or None,
                        importance=importance,
                        tags=body.get("tags") or ["interactive"],
                    )
                    self._send_json(res, HTTPStatus.CREATED)
                    return

                if path == "/api/memories/promote":
                    mem_id = body.get("memory_id", "")
                    target_type = body.get("target_type", "shared")
                    res = ctx.adapter.promote_memory(mem_id, target_type=target_type)
                    code = HTTPStatus.OK if "error" not in res else HTTPStatus.NOT_FOUND
                    self._send_json(res, code)
                    return

                if path == "/api/search":
                    dp_id = body.get("datapack_id", DEMO_DATAPACK_ID)
                    query = (body.get("query") or "").strip()
                    if not query:
                        self._send_json({"error": "query is required"}, HTTPStatus.BAD_REQUEST)
                        return
                    top_k = max(1, min(50, int(body.get("top_k", 5))))
                    res = ctx.adapter.search_memories(
                        datapack_id=dp_id,
                        query=query,
                        top_k=top_k,
                        include_superseded=bool(body.get("include_superseded", False)),
                        mode=body.get("mode", "hybrid"),
                    )
                    self._send_json(res)
                    return

                if path == "/api/context-pack":
                    dp_id = body.get("datapack_id", DEMO_DATAPACK_ID)
                    query = (body.get("query") or "").strip()
                    if not query:
                        self._send_json({"error": "query is required"}, HTTPStatus.BAD_REQUEST)
                        return
                    token_budget = max(16, min(8000, int(body.get("token_budget", 280))))
                    top_k = max(1, min(50, int(body.get("top_k", 6))))
                    pack = ctx.store.build_context_pack(
                        datapack_id=dp_id,
                        query=query,
                        agent_id=body.get("agent_id", "claude-architect"),
                        session_id=body.get("session_id", "S-Live-Query"),
                        token_budget=token_budget,
                        top_k=top_k,
                    )
                    self._send_json(pack)
                    return

                if path == "/api/replay":
                    up_to = max(1, min(len(REPLAY_SESSIONS), int(body.get("up_to_session", len(REPLAY_SESSIONS)))))
                    dp_id = body.get("datapack_id", DEMO_DATAPACK_ID)
                    ctx.last_replay = seed_demo_scenario(
                        ctx.store,
                        datapack_id=dp_id,
                        up_to_session=up_to,
                    )
                    self._send_json(ctx.last_replay)
                    return

                self._send_json({"error": f"Unknown route: {path}"}, HTTPStatus.NOT_FOUND)
            except (KeyError, ValueError, TypeError) as exc:
                self._send_json({"error": f"Bad request: {exc}"}, HTTPStatus.BAD_REQUEST)
            except Exception as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)

    return ChronoMeshRequestHandler


def create_server(
    host: str = "127.0.0.1",
    port: int = 8787,
    *,
    db_path: str | Path = ":memory:",
    meko_mode: str = "offline-deterministic",
    seed_demo: bool = True,
) -> Tuple[ThreadingHTTPServer, ChronoMeshAppContext]:
    ctx = ChronoMeshAppContext(db_path=db_path, meko_mode=meko_mode, seed_demo=seed_demo)
    httpd = ThreadingHTTPServer((host, port), make_handler(ctx))
    return httpd, ctx
