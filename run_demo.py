"""One-command launcher for ChronoMesh demo & interactive dashboard."""

from __future__ import annotations

import argparse
from pathlib import Path

from chronomesh.benchmark import format_markdown_table, run_benchmark
from chronomesh.server import create_server


def main() -> int:
    parser = argparse.ArgumentParser(description="Launch ChronoMesh interactive demo server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--db", default="chronomesh_demo.db")
    parser.add_argument(
        "--meko-mode",
        choices=["offline-deterministic", "live-meko"],
        default="offline-deterministic",
    )
    parser.add_argument("--benchmark-only", action="store_true", help="Run benchmark and exit")
    args = parser.parse_args()

    out_json = Path(__file__).resolve().parent / "benchmark_results.json"
    report = run_benchmark(output_json=out_json)
    print("=== ChronoMesh Quantitative Benchmark ===")
    print(format_markdown_table(report))

    if args.benchmark_only:
        return 0

    httpd, ctx = create_server(
        host=args.host,
        port=args.port,
        db_path=args.db,
        meko_mode=args.meko_mode,
        seed_demo=True,
    )
    ctx.cached_benchmark = report
    print(f"\nDashboard URL : http://{args.host}:{args.port}")
    print(f"MCP Endpoint  : http://{args.host}:{args.port}/mcp")
    print(f"Meko Mode     : {ctx.adapter.mode}")
    print("Press Ctrl+C to stop.")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        ctx.store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
