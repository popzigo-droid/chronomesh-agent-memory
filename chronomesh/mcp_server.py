"""JSON-RPC 2.0 Model Context Protocol (MCP) Server for ChronoMesh + Meko.

Exposes Meko-compatible context tools over stdio (for Claude Code, Cursor, Codex)
and programmatic JSON-RPC dispatch (for HTTP `/mcp` bridge & automated testing):
  - datapack_list
  - datapack_create
  - memory_add
  - memory_search
  - memory_promote
  - context_pack_build
  - contradiction_list
  - audit_verify
"""

from __future__ import annotations

import json
import sys
from typing import Any, Dict, List

from .meko_adapter import MekoContextAdapter
from .store import ChronoMeshStore

PROTOCOL_VERSION = "2025-03-26"

TOOL_DEFINITIONS: List[Dict[str, Any]] = [
    {
        "name": "datapack_list",
        "description": "List all shared Meko-compatible datapacks in ChronoMesh.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "datapack_create",
        "description": "Create a new multi-agent shared datapack.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "description": {"type": "string"},
                "datapack_id": {"type": "string"},
                "tags": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["name"],
        },
    },
    {
        "name": "memory_add",
        "description": "Store a persistent memory with automatic temporal contradiction detection & fact superseding.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "datapack_id": {"type": "string"},
                "content": {"type": "string"},
                "memory_type": {
                    "type": "string",
                    "enum": ["working", "episodic", "semantic", "procedural", "shared"],
                },
                "agent_id": {"type": "string"},
                "session_id": {"type": "string"},
                "fact_key": {"type": "string"},
                "fact_value": {"type": "string"},
                "importance": {"type": "number"},
                "tags": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["datapack_id", "content"],
        },
    },
    {
        "name": "memory_search",
        "description": "Hybrid SQLite FTS5 BM25 + vector cosine + Ebbinghaus temporal decay search.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "datapack_id": {"type": "string"},
                "query": {"type": "string"},
                "top_k": {"type": "integer"},
                "include_superseded": {"type": "boolean"},
            },
            "required": ["datapack_id", "query"],
        },
    },
    {
        "name": "memory_promote",
        "description": "Promote a working/episodic memory into durable shared memory.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "memory_id": {"type": "string"},
                "target_type": {"type": "string"},
            },
            "required": ["memory_id"],
        },
    },
    {
        "name": "context_pack_build",
        "description": "Build a token-budgeted context pack for an agent and record a SHA-256 decision trace.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "datapack_id": {"type": "string"},
                "query": {"type": "string"},
                "agent_id": {"type": "string"},
                "session_id": {"type": "string"},
                "token_budget": {"type": "integer"},
                "top_k": {"type": "integer"},
            },
            "required": ["datapack_id", "query"],
        },
    },
    {
        "name": "contradiction_list",
        "description": "Inspect all automatically resolved temporal contradictions in a datapack.",
        "inputSchema": {
            "type": "object",
            "properties": {"datapack_id": {"type": "string"}},
            "required": ["datapack_id"],
        },
    },
    {
        "name": "audit_verify",
        "description": "Verify cryptographic SHA-256 integrity of the decision trace audit chain.",
        "inputSchema": {
            "type": "object",
            "properties": {"datapack_id": {"type": "string"}},
            "required": ["datapack_id"],
        },
    },
]


class ChronoMeshMCPServer:
    """Zero-dependency MCP JSON-RPC 2.0 dispatcher."""

    def __init__(self, adapter: MekoContextAdapter) -> None:
        self.adapter = adapter
        self.store: ChronoMeshStore = adapter.store

    def handle_rpc(self, request: Dict[str, Any]) -> Dict[str, Any]:
        req_id = request.get("id")
        method = request.get("method", "")
        params = request.get("params") or {}

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "chronomesh-meko-mcp", "version": "1.0.0"},
                },
            }

        if method == "tools/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"tools": TOOL_DEFINITIONS},
            }

        if method == "tools/call":
            tool_name = params.get("name", "")
            args = params.get("arguments") or {}
            try:
                result_obj = self._dispatch_tool(tool_name, args)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [
                            {
                                "type": "text",
                                "text": json.dumps(result_obj, indent=2),
                            }
                        ],
                        "structuredContent": result_obj,
                        "isError": False,
                    },
                }
            except Exception as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": str(exc)},
                }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Unknown MCP method: {method}"},
        }

    def _dispatch_tool(self, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        if name == "datapack_list":
            return self.adapter.list_datapacks()
        if name == "datapack_create":
            return self.adapter.create_datapack(
                name=args["name"],
                description=args.get("description", ""),
                datapack_id=args.get("datapack_id"),
                tags=args.get("tags"),
            )
        if name == "memory_add":
            return self.adapter.add_memory(
                datapack_id=args["datapack_id"],
                content=args["content"],
                memory_type=args.get("memory_type", "semantic"),
                agent_id=args.get("agent_id", "mcp-agent"),
                session_id=args.get("session_id", "mcp-session"),
                fact_key=args.get("fact_key"),
                fact_value=args.get("fact_value"),
                importance=float(args.get("importance", 0.8)),
                tags=args.get("tags"),
            )
        if name == "memory_search":
            return self.adapter.search_memories(
                datapack_id=args["datapack_id"],
                query=args["query"],
                top_k=int(args.get("top_k", 5)),
                include_superseded=bool(args.get("include_superseded", False)),
            )
        if name == "memory_promote":
            return self.adapter.promote_memory(
                memory_id=args["memory_id"],
                target_type=args.get("target_type", "shared"),
            )
        if name == "context_pack_build":
            return self.store.build_context_pack(
                datapack_id=args["datapack_id"],
                query=args["query"],
                agent_id=args.get("agent_id", "mcp-agent"),
                session_id=args.get("session_id", "mcp-session"),
                token_budget=int(args.get("token_budget", 320)),
                top_k=int(args.get("top_k", 6)),
            )
        if name == "contradiction_list":
            return {
                "datapack_id": args["datapack_id"],
                "contradictions": [
                    c.to_dict() for c in self.store.list_contradictions(args["datapack_id"])
                ],
            }
        if name == "audit_verify":
            return self.store.verify_audit_chain(args["datapack_id"])
        raise ValueError(f"Unsupported tool: {name}")

    def run_stdio(self) -> None:
        """Serve line-delimited JSON-RPC 2.0 MCP requests on stdin/stdout."""
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "id" not in req:
                # Notification (e.g., notifications/initialized) — no response
                continue
            resp = self.handle_rpc(req)
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
