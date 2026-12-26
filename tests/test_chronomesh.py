"""Comprehensive automated test suite for ChronoMesh (22 unit & integration tests)."""

from __future__ import annotations

import json
import threading
import time
import unittest
import urllib.request
from pathlib import Path
from tempfile import TemporaryDirectory

from chronomesh.benchmark import format_markdown_table, run_benchmark
from chronomesh.decay import compute_retention, reinforce_stability
from chronomesh.demo_scenarios import DEMO_DATAPACK_ID, seed_demo_scenario
from chronomesh.mcp_server import ChronoMeshMCPServer
from chronomesh.meko_adapter import MekoContextAdapter
from chronomesh.models import MemoryStatus, MemoryType
from chronomesh.server import create_server
from chronomesh.store import ChronoMeshStore
from chronomesh.vectorizer import cosine_similarity, embed_text, estimate_tokens


class TestVectorizerAndDecay(unittest.TestCase):
    def test_01_synonym_vector_similarity(self) -> None:
        v1 = embed_text("Primary postgres db stores financial ledger transactions")
        v2 = embed_text("Core postgresql database persists financial ledger entries")
        v_other = embed_text("CSS padding alignment for mobile navbar dropdown menu")
        self.assertGreater(cosine_similarity(v1, v2), cosine_similarity(v1, v_other))
        self.assertGreater(cosine_similarity(v1, v2), 0.35)

    def test_02_token_estimator_bounds(self) -> None:
        self.assertEqual(estimate_tokens(""), 0)
        short_t = estimate_tokens("Hello world")
        long_t = estimate_tokens("YugabyteDB distributed SQL database with Raft consensus " * 10)
        self.assertGreater(short_t, 0)
        self.assertGreater(long_t, short_t * 5)

    def test_03_ebbinghaus_decay_monotonic(self) -> None:
        fresh = compute_retention(importance=0.8, stability_days=10.0, age_days=0.0, memory_type="working")
        aged = compute_retention(importance=0.8, stability_days=10.0, age_days=30.0, memory_type="working")
        self.assertGreater(fresh, aged)
        self.assertGreaterEqual(aged, 0.05)

    def test_04_spaced_repetition_reinforcement_slows_decay(self) -> None:
        r_no_access = compute_retention(importance=0.8, stability_days=10.0, age_days=20.0, access_count=0)
        r_reused = compute_retention(importance=0.8, stability_days=10.0, age_days=20.0, access_count=8)
        self.assertGreater(r_reused, r_no_access)
        boosted = reinforce_stability(10.0, 0.9)
        self.assertGreater(boosted, 12.0)


class TestStoreHybridAndContradictions(unittest.TestCase):
    def setUp(self) -> None:
        self.store = ChronoMeshStore(":memory:")
        self.store.create_datapack("Core Engineering", "Test datapack", datapack_id="dp-test")

    def tearDown(self) -> None:
        self.store.close()

    def test_05_datapack_crud(self) -> None:
        dps = self.store.list_datapacks()
        self.assertEqual(len(dps), 1)
        self.assertEqual(dps[0].datapack_id, "dp-test")

    def test_06_structured_fact_key_contradiction_supersedes_old(self) -> None:
        m1, c1 = self.store.add_memory(
            "dp-test",
            "Session cache backend uses Redis standalone.",
            fact_key="infra.cache_backend",
            fact_value="redis-standalone",
            created_at=1000.0,
        )
        self.assertEqual(len(c1), 0)

        m2, c2 = self.store.add_memory(
            "dp-test",
            "Session cache migrated to YugabyteDB distributed tables.",
            fact_key="infra.cache_backend",
            fact_value="yugabytedb-distributed",
            created_at=2000.0,
        )
        self.assertEqual(len(c2), 1)
        self.assertEqual(c2[0].old_memory_id, m1.memory_id)
        self.assertEqual(c2[0].new_memory_id, m2.memory_id)

        old_refetched = self.store.get_memory(m1.memory_id)
        self.assertIsNotNone(old_refetched)
        assert old_refetched is not None
        self.assertEqual(old_refetched.status, MemoryStatus.SUPERSEDED.value)
        self.assertEqual(old_refetched.superseded_by, m2.memory_id)

    def test_07_semantic_polarity_contradiction_without_explicit_key(self) -> None:
        m1, _ = self.store.add_memory(
            "dp-test",
            "Authentication tokens use HS256 symmetric signing keys across gateway.",
            created_at=1000.0,
        )
        m2, cons = self.store.add_memory(
            "dp-test",
            "Authentication tokens must never use HS256 symmetric signing keys; HS256 is prohibited.",
            created_at=2000.0,
        )
        self.assertGreaterEqual(len(cons), 1)
        old = self.store.get_memory(m1.memory_id)
        assert old is not None
        self.assertEqual(old.status, MemoryStatus.SUPERSEDED.value)
        self.assertEqual(old.superseded_by, m2.memory_id)

    def test_08_numeric_parameter_change_contradiction(self) -> None:
        m1, _ = self.store.add_memory(
            "dp-test",
            "Upstream payment settlement HTTP timeout is configured to 15000 ms.",
            created_at=1000.0,
        )
        m2, cons = self.store.add_memory(
            "dp-test",
            "Upstream payment settlement HTTP timeout updated to 3500 ms.",
            created_at=2000.0,
        )
        self.assertGreaterEqual(len(cons), 1)
        old = self.store.get_memory(m1.memory_id)
        assert old is not None
        self.assertEqual(old.status, MemoryStatus.SUPERSEDED.value)
        self.assertEqual(old.superseded_by, m2.memory_id)

    def test_09_fts5_safe_query_handles_punctuation(self) -> None:
        self.store.add_memory("dp-test", "POST /v2/transfers requires Idempotency-Key header!", tags=["api"])
        hits = self.store.search("dp-test", 'What about "/v2/transfers" + (Idempotency-Key) ???')
        self.assertGreaterEqual(len(hits), 1)
        self.assertIn("Idempotency-Key", hits[0].memory.content)

    def test_10_superseded_excluded_by_default_and_available_for_audit(self) -> None:
        m1, _ = self.store.add_memory(
            "dp-test", "Rate limit is 100 req/min", fact_key="api.rate_limit", fact_value="100 req/min", created_at=1000.0
        )
        m2, _ = self.store.add_memory(
            "dp-test", "Rate limit raised to 600 req/min", fact_key="api.rate_limit", fact_value="600 req/min", created_at=2000.0
        )
        active_hits = self.store.search("dp-test", "rate limit", include_superseded=False)
        active_ids = [h.memory.memory_id for h in active_hits]
        self.assertIn(m2.memory_id, active_ids)
        self.assertNotIn(m1.memory_id, active_ids)

        audit_hits = self.store.search("dp-test", "rate limit", include_superseded=True)
        audit_ids = [h.memory.memory_id for h in audit_hits]
        self.assertIn(m1.memory_id, audit_ids)
        self.assertIn(m2.memory_id, audit_ids)

    def test_11_memory_promote_increases_stability_and_type(self) -> None:
        m, _ = self.store.add_memory("dp-test", "Working draft note on zero-downtime migration", memory_type="working", importance=0.5)
        promoted = self.store.promote_memory(m.memory_id, target_type=MemoryType.SHARED.value)
        assert promoted is not None
        self.assertEqual(promoted.memory_type, MemoryType.SHARED.value)
        self.assertGreater(promoted.stability_days, m.stability_days)
        self.assertGreater(promoted.importance, m.importance)

    def test_12_context_pack_token_budget_and_savings(self) -> None:
        for i in range(20):
            self.store.add_memory(
                "dp-test",
                f"Historical session log #{i}: miscellaneous build pipeline diagnostics and artifact checksums.",
                memory_type="working",
                importance=0.35,
                created_at=1000.0 + i,
            )
        self.store.add_memory(
            "dp-test",
            "Authoritative rule: All ledger writes use YugabyteDB distributed transactions with RF=3.",
            memory_type="shared",
            fact_key="infra.primary_db",
            fact_value="yugabytedb-rf3",
            importance=0.96,
            created_at=5000.0,
        )
        pack = self.store.build_context_pack("dp-test", "Which database handles ledger writes?", token_budget=120, top_k=3)
        self.assertGreater(pack["token_savings_pct"], 70.0)
        self.assertLessEqual(pack["prompt_tokens_used"], 120)
        self.assertIsNotNone(pack["decision_trace"])

    def test_13_audit_chain_detects_tampering(self) -> None:
        self.store.add_memory("dp-test", "YugabyteDB ledger rule", memory_type="shared")
        self.store.build_context_pack("dp-test", "ledger rule")
        self.store.build_context_pack("dp-test", "ledger rule again")
        ok = self.store.verify_audit_chain("dp-test")
        self.assertTrue(ok["valid"])
        self.assertEqual(ok["count"], 2)

        # Simulate malicious SQL tampering on decision summary
        self.store._conn.execute("UPDATE decision_traces SET decision_summary = 'TAMPERED' WHERE seq = 1")
        self.store._conn.commit()
        tampered = self.store.verify_audit_chain("dp-test")
        self.assertFalse(tampered["valid"])
        self.assertEqual(tampered["broken_at_index"], 0)

    def test_14_sqlite_persistence_across_reopen(self) -> None:
        with TemporaryDirectory() as tmp:
            db_file = Path(tmp) / "persist.db"
            s1 = ChronoMeshStore(db_file)
            s1.add_memory("dp-persist", "Persisted architectural constraint for RS256 JWKS.", fact_key="security.jwt_alg", fact_value="rs256")
            s1.close()

            s2 = ChronoMeshStore(db_file)
            hits = s2.search("dp-persist", "RS256 JWKS")
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0].memory.fact_value, "rs256")
            s2.close()


class TestMekoAdapterAndMCP(unittest.TestCase):
    def setUp(self) -> None:
        self.store = ChronoMeshStore(":memory:")
        self.adapter = MekoContextAdapter(self.store, mode="offline-deterministic")
        self.mcp = ChronoMeshMCPServer(self.adapter)

    def tearDown(self) -> None:
        self.store.close()

    def test_15_meko_offline_deterministic_operations(self) -> None:
        dp_res = self.adapter.create_datapack("Alpha Pack", datapack_id="dp-alpha")
        self.assertEqual(dp_res["mode"], "offline-deterministic")
        self.assertFalse(dp_res["meko_synced"])

        add_res = self.adapter.ingest_conversation_turn(
            "dp-alpha",
            "conv-1",
            "claude-architect",
            "Use TLS 1.3 for all internal gRPC channels.",
            fact_key="security.tls",
            fact_value="tls-1.3",
        )
        self.assertIn("memory", add_res)
        search_res = self.adapter.search_memories("dp-alpha", "TLS 1.3 gRPC")
        self.assertEqual(len(search_res["hits"]), 1)

    def test_16_meko_live_mode_graceful_fallback(self) -> None:
        # Point at an unroutable localhost closed port to test fast graceful fallback
        self.adapter.configure(mode="live-meko", base_url="http://127.0.0.1:1/api/v1")
        self.adapter.timeout_sec = 0.25
        ping = self.adapter.ping_meko()
        self.assertFalse(ping["reachable"])
        # Write still succeeds locally with zero exception
        res = self.adapter.add_memory("dp-fallback", "Local fallback keeps agent running cleanly.")
        self.assertFalse(res["meko_synced"])
        self.assertEqual(res["memory"]["content"], "Local fallback keeps agent running cleanly.")

    def test_17_mcp_jsonrpc_initialize_and_tools_list(self) -> None:
        init = self.mcp.handle_rpc({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        self.assertEqual(init["result"]["serverInfo"]["name"], "chronomesh-meko-mcp")
        tools = self.mcp.handle_rpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        names = {t["name"] for t in tools["result"]["tools"]}
        self.assertTrue({"datapack_list", "memory_add", "memory_search", "context_pack_build", "audit_verify"}.issubset(names))

    def test_18_mcp_tools_call_end_to_end(self) -> None:
        r1 = self.mcp.handle_rpc(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "memory_add",
                    "arguments": {
                        "datapack_id": "dp-mcp",
                        "content": "Primary database is YugabyteDB RF=3",
                        "fact_key": "infra.db",
                        "fact_value": "yugabytedb",
                    },
                },
            }
        )
        self.assertFalse(r1["result"]["isError"])
        r2 = self.mcp.handle_rpc(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "context_pack_build",
                    "arguments": {"datapack_id": "dp-mcp", "query": "primary database"},
                },
            }
        )
        self.assertEqual(len(r2["result"]["structuredContent"]["hits"]), 1)
        r3 = self.mcp.handle_rpc(
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {"name": "audit_verify", "arguments": {"datapack_id": "dp-mcp"}},
            }
        )
        self.assertTrue(r3["result"]["structuredContent"]["valid"])


class TestDemoBenchmarkAndHttpServer(unittest.TestCase):
    def test_19_demo_scenario_resolves_all_4_contradictions(self) -> None:
        store = ChronoMeshStore(":memory:")
        res = seed_demo_scenario(store, up_to_session=6)
        stats = res["snapshot"]["stats"]
        self.assertEqual(res["sessions_replayed"], 6)
        self.assertGreaterEqual(stats["contradictions_resolved"], 4)
        self.assertTrue(stats["audit_valid"])
        store.close()

    def test_20_quantitative_benchmark_beats_baselines(self) -> None:
        report = run_benchmark()
        s = report["summary"]
        self.assertEqual(report["corpus"]["total_memories"], 60)
        self.assertEqual(report["corpus"]["contradictions_auto_detected"], 6)
        self.assertGreaterEqual(s["chronomesh_recall_at_3"], 90.0)
        self.assertEqual(s["chronomesh_contradiction_accuracy_pct"], 100.0)
        self.assertEqual(s["chronomesh_stale_leakage_pct"], 0.0)
        self.assertGreaterEqual(s["chronomesh_token_savings_pct"], 80.0)
        md = format_markdown_table(report)
        self.assertIn("ChronoMesh Hybrid", md)

    def test_21_http_server_routes_and_mcp_endpoint(self) -> None:
        httpd, ctx = create_server(host="127.0.0.1", port=0, db_path=":memory:", seed_demo=True)
        port = httpd.server_address[1]
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        try:
            base = f"http://127.0.0.1:{port}"
            # Static dashboard loads cleanly
            with urllib.request.urlopen(f"{base}/", timeout=5) as r:
                html = r.read().decode("utf-8")
                self.assertEqual(r.status, 200)
                self.assertIn("ChronoMesh", html)

            # Graph API
            with urllib.request.urlopen(f"{base}/api/graph?datapack_id={DEMO_DATAPACK_ID}", timeout=5) as r:
                graph = json.loads(r.read().decode("utf-8"))
                self.assertTrue(graph["stats"]["audit_valid"])
                self.assertGreaterEqual(graph["stats"]["contradictions_resolved"], 4)

            # POST /api/context-pack
            req = urllib.request.Request(
                f"{base}/api/context-pack",
                data=json.dumps({"datapack_id": DEMO_DATAPACK_ID, "query": "What JWT algorithm is active?"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as r:
                pack = json.loads(r.read().decode("utf-8"))
                self.assertGreater(len(pack["hits"]), 0)
                self.assertIn("RS256", pack["hits"][0]["memory"]["content"])

            # POST /mcp JSON-RPC
            mcp_req = urllib.request.Request(
                f"{base}/mcp",
                data=json.dumps({"jsonrpc": "2.0", "id": 99, "method": "tools/list"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(mcp_req, timeout=5) as r:
                mcp_resp = json.loads(r.read().decode("utf-8"))
                self.assertGreaterEqual(len(mcp_resp["result"]["tools"]), 8)
        finally:
            httpd.shutdown()
            httpd.server_close()
            ctx.store.close()
            t.join(timeout=2)

    def test_22_session_replay_progressive_state(self) -> None:
        store = ChronoMeshStore(":memory:")
        s1 = seed_demo_scenario(store, up_to_session=1)
        self.assertEqual(s1["snapshot"]["stats"]["contradictions_resolved"], 0)
        s3 = seed_demo_scenario(store, up_to_session=3)
        self.assertEqual(s3["snapshot"]["stats"]["contradictions_resolved"], 2)
        s4 = seed_demo_scenario(store, up_to_session=4)
        self.assertEqual(s4["snapshot"]["stats"]["contradictions_resolved"], 4)
        store.close()

    def test_23_live_meko_http_adapter_sync_with_bearer_auth(self) -> None:
        from http.server import BaseHTTPRequestHandler, HTTPServer

        received_calls: list[tuple[str, str, str]] = []

        class MockMekoHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

            def _reply(self) -> None:
                length = int(self.headers.get("Content-Length", "0") or "0")
                if length:
                    self.rfile.read(length)
                received_calls.append((self.command, self.path, self.headers.get("Authorization", "")))
                body = json.dumps({"ok": True, "path": self.path}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:  # noqa: N802
                self._reply()

            def do_POST(self) -> None:  # noqa: N802
                self._reply()

        mock_srv = HTTPServer(("127.0.0.1", 0), MockMekoHandler)
        port = mock_srv.server_address[1]
        th = threading.Thread(target=mock_srv.serve_forever, daemon=True)
        th.start()
        store = ChronoMeshStore(":memory:")
        try:
            adapter = MekoContextAdapter(
                store,
                mode="live-meko",
                base_url=f"http://127.0.0.1:{port}/api/v1",
                api_key="test-token-123",
                timeout_sec=2.0,
            )
            ping = adapter.ping_meko()
            self.assertTrue(ping["reachable"])
            dp_res = adapter.create_datapack("Live Pack", datapack_id="dp-live")
            self.assertTrue(dp_res["meko_synced"])
            add_res = adapter.add_memory("dp-live", "Live Meko write-through memory", memory_type="working")
            self.assertTrue(add_res["meko_synced"])
            search_res = adapter.search_memories("dp-live", "write-through")
            self.assertTrue(search_res["meko_federated"])
            prom_res = adapter.promote_memory(add_res["memory"]["memory_id"], target_type="shared")
            self.assertTrue(prom_res["meko_synced"])

            paths = [p for _, p, _ in received_calls]
            self.assertIn("/api/v1/datapacks", paths)
            self.assertIn("/api/v1/memories", paths)
            self.assertIn("/api/v1/memories/search", paths)
            self.assertTrue(any(p.endswith("/promote") for p in paths))
            self.assertTrue(all(auth == "Bearer test-token-123" for _, _, auth in received_calls))
        finally:
            mock_srv.shutdown()
            mock_srv.server_close()
            store.close()
            th.join(timeout=2)

    def test_24_web_ui_zero_cdn_and_dom_integrity(self) -> None:
        import re

        web_dir = Path(__file__).resolve().parent.parent / "chronomesh" / "web"
        html = (web_dir / "index.html").read_text(encoding="utf-8")
        css = (web_dir / "styles.css").read_text(encoding="utf-8")
        js = (web_dir / "app.js").read_text(encoding="utf-8")

        # Zero external CDN dependencies (100% self-contained)
        for content in (html, css, js):
            self.assertNotIn("cdn.jsdelivr.net", content)
            self.assertNotIn("unpkg.com", content)
            self.assertNotIn("cdnjs.cloudflare.com", content)

        # Every static DOM ID referenced via getElementById in app.js exists in index.html
        ids_in_js = set(re.findall(r'getElementById\("([^"]+)"\)', js))
        dynamic_ids = {"btnPromoteNode"}  # rendered inside node inspector template
        for dom_id in ids_in_js - dynamic_ids:
            self.assertIn(f'id="{dom_id}"', html, f"Missing DOM id={dom_id} in index.html")

        # Anti-overlap CSS guards present
        self.assertIn("min-width: 0", css)
        self.assertIn("overflow-wrap", css)

    def test_25_http_security_headers_and_csp(self) -> None:
        httpd, ctx = create_server(port=0, seed_demo=False)
        port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health") as resp:
                self.assertEqual(resp.status, 200)
                self.assertEqual(resp.headers.get("X-Content-Type-Options"), "nosniff")
                self.assertEqual(resp.headers.get("X-Frame-Options"), "DENY")
                self.assertEqual(resp.headers.get("Referrer-Policy"), "no-referrer")
                self.assertIn("script-src 'self'", resp.headers.get("Content-Security-Policy", ""))
                self.assertIn("camera=()", resp.headers.get("Permissions-Policy", ""))
        finally:
            httpd.shutdown()
            httpd.server_close()
            ctx.store.close()
            thread.join(timeout=2)

    def test_26_http_rejects_non_object_json_and_non_finite_importance(self) -> None:
        httpd, ctx = create_server(port=0, seed_demo=True)
        port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            for raw_body in (b"null", b"[]", b"{bad"):
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/search",
                    data=raw_body,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx_err:
                    urllib.request.urlopen(req)
                self.assertEqual(ctx_err.exception.code, 400)
                ctx_err.exception.close()

            req_bad_imp = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/memories",
                data=json.dumps({"content": "Valid fact", "importance": "not-a-number"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx_err2:
                urllib.request.urlopen(req_bad_imp)
            self.assertEqual(ctx_err2.exception.code, 400)
            ctx_err2.exception.close()

            req_path = urllib.request.Request(f"http://127.0.0.1:{port}/../pyproject.toml", method="GET")
            with self.assertRaises(urllib.error.HTTPError) as ctx_err3:
                urllib.request.urlopen(req_path)
            self.assertIn(ctx_err3.exception.code, (400, 404))
            ctx_err3.exception.close()
        finally:
            httpd.shutdown()
            httpd.server_close()
            ctx.store.close()
            thread.join(timeout=2)

    def test_27_http_clamps_numeric_bounds(self) -> None:
        httpd, ctx = create_server(port=0, seed_demo=True)
        port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            req_mem = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/memories",
                data=json.dumps({"content": "Clamped importance note", "importance": 9.5}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_mem) as resp:
                self.assertEqual(resp.status, 201)
                created = json.loads(resp.read().decode("utf-8"))
                self.assertLessEqual(created["memory"]["importance"], 1.0)

            req_search = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/search",
                data=json.dumps({"query": "JWT", "top_k": -5}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_search) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertGreaterEqual(len(data["hits"]), 1)
        finally:
            httpd.shutdown()
            httpd.server_close()
            ctx.store.close()
            thread.join(timeout=2)

    def test_28_mcp_unknown_method_and_tool_return_error(self) -> None:
        store = ChronoMeshStore(":memory:")
        mcp = ChronoMeshMCPServer(MekoContextAdapter(store))
        bad_method = mcp.handle_rpc({"jsonrpc": "2.0", "id": 1, "method": "does/not/exist"})
        self.assertIn("error", bad_method)
        bad_tool = mcp.handle_rpc(
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "ghost_tool", "arguments": {}}}
        )
        self.assertTrue("error" in bad_tool or bad_tool.get("result", {}).get("isError"))


if __name__ == "__main__":
    unittest.main()
