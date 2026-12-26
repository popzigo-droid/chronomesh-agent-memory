"""Command-line interface for ChronoMesh."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Optional

from .benchmark import format_markdown_table, run_benchmark
from .demo_scenarios import DEMO_DATAPACK_ID, seed_demo_scenario
from .mcp_server import ChronoMeshMCPServer
from .meko_adapter import MekoContextAdapter
from .server import create_server
from .store import ChronoMeshStore


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="chronomesh",
        description="ChronoMesh — Persistent Multi-Agent Memory & Meko Context Engine",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_serve = sub.add_parser("serve", help="Run local Web UI dashboard, REST API, and /mcp server")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8787)
    p_serve.add_argument("--db", default="chronomesh_demo.db")
    p_serve.add_argument(
        "--meko-mode",
        choices=["offline-deterministic", "live-meko"],
        default="offline-deterministic",
    )

    p_bench = sub.add_parser("benchmark", help="Run quantitative retrieval & token-savings benchmark")
    p_bench.add_argument("--out", default="benchmark_results.json")

    p_demo = sub.add_parser("demo", help="Run headless 4-agent 6-session replay and print summary")
    p_demo.add_argument("--db", default=":memory:")

    p_mcp = sub.add_parser("mcp", help="Run stdio JSON-RPC 2.0 MCP server for Claude Code / Cursor / Codex")
    p_mcp.add_argument("--db", default="chronomesh_mcp.db")
    p_mcp.add_argument(
        "--meko-mode",
        choices=["offline-deterministic", "live-meko"],
        default="offline-deterministic",
    )

    args = parser.parse_args(argv)

    if args.command == "benchmark":
        out_path = Path(args.out)
        report = run_benchmark(output_json=out_path)
        print(format_markdown_table(report))
        print(f"\nSaved benchmark report to {out_path}")
        return 0

    if args.command == "demo":
        store = ChronoMeshStore(args.db)
        res = seed_demo_scenario(store)
        stats = res["snapshot"]["stats"]
        print(json.dumps({"datapack_id": DEMO_DATAPACK_ID, "stats": stats}, indent=2))
        store.close()
        return 0

    if args.command == "mcp":
        store = ChronoMeshStore(args.db)
        seed_demo_scenario(store)
        adapter = MekoContextAdapter(store, mode=args.meko_mode)
        server = ChronoMeshMCPServer(adapter)
        server.run_stdio()
        store.close()
        return 0

    if args.command == "serve":
        httpd, ctx = create_server(
            host=args.host,
            port=args.port,
            db_path=args.db,
            meko_mode=args.meko_mode,
            seed_demo=True,
        )
        print(f"ChronoMesh Dashboard running at http://{args.host}:{args.port}")
        print(f"Meko Adapter Mode: {ctx.adapter.mode} | MCP JSON-RPC: http://{args.host}:{args.port}/mcp")
        print("Press Ctrl+C to stop.")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            httpd.server_close()
            ctx.store.close()
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
