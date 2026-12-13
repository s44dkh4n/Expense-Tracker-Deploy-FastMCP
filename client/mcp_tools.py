from __future__ import annotations

import copy
import json
from contextlib import AsyncExitStack
from typing import Any, Iterable

from fastmcp import Client
from langchain_core.tools import StructuredTool
from langgraph.types import interrupt


def _result_to_text(result: Any) -> str:
    """Turn a fastmcp CallToolResult into a string the LLM can read."""
    structured = getattr(result, "structured_content", None)
    if structured:
        return json.dumps(structured, default=str)

    parts = []
    for block in getattr(result, "content", None) or []:
        text = getattr(block, "text", None)
        parts.append(text if text is not None else str(block))
    text = "\n".join(parts) if parts else str(getattr(result, "data", result))

    if getattr(result, "is_error", False):
        return f"Tool error: {text}"
    return text


def _wrap_tool(client: Client, mcp_tool: Any, prefix: str, needs_approval: bool) -> StructuredTool:
    tool_name = mcp_tool.name
    public_name = f"{prefix}_{tool_name}"

    async def _call(**kwargs: Any) -> str:
        if needs_approval:
            
            decision = interrupt({
                "type": "tool_approval",
                "tool": public_name,
                "args": kwargs,
                "message": f"Approve call to {public_name} with {kwargs}?",
            })
            approved = decision.get("approved") if isinstance(decision, dict) else bool(decision)
            if not approved:
                return f"The user rejected the call to {public_name}. Do not retry it unless asked."

        result = await client.call_tool(tool_name, kwargs, raise_on_error=False)
        return _result_to_text(result)

    return StructuredTool.from_function(
        coroutine=_call,
        name=public_name,
        description=mcp_tool.description or public_name,
        args_schema=_input_schema(mcp_tool),  
    )


def _input_schema(mcp_tool: Any) -> dict:
    # MCP SDK v2 renamed inputSchema -> input_schema; support both
    schema = getattr(mcp_tool, "input_schema", None)
    if schema is None:
        schema = getattr(mcp_tool, "inputSchema", None)
    return _relax_date_formats(copy.deepcopy(schema or {"type": "object", "properties": {}}))


def _relax_date_formats(node: Any) -> Any:
    """Drop "format": "date-time"/"date" from the schema shown to the LLM.

    Groq validates tool arguments strictly, so a server parameter typed as datetime rejected
    "2026-12-13" with "not valid date-time" even though the server itself accepts date-only
    strings. The server still validates the value; the LLM is just told which forms work.
    """
    if isinstance(node, dict):
        if node.get("format") in ("date-time", "date"):
            node.pop("format")
            hint = "Date as YYYY-MM-DD or YYYY-MM-DD HH:MM:SS."
            node["description"] = f"{node['description']} {hint}" if node.get("description") else hint
        for value in node.values():
            _relax_date_formats(value)
    elif isinstance(node, list):
        for item in node:
            _relax_date_formats(item)
    return node


async def load_mcp_tools(
    stack: AsyncExitStack,
    servers: dict[str, Any],
    approval_required: Iterable[str] = (),
) -> list[StructuredTool]:
    """
    Connect to each server and return its tools as LangChain tools.

    servers: {"prefix": transport}, where transport is anything fastmcp.Client accepts:
             a path to a .py server (stdio), an http(s) URL, or a FastMCP instance (in-memory).
             A value may also be a dict: {"transport": ..., "auth": "<bearer token>"}.
    approval_required: tool names (without prefix) that need human approval, e.g. {"delete_expense"}.

    Connections stay open until `stack` is closed. A server that fails to connect is skipped with a warning.
    """
    approval = set(approval_required)
    tools: list[StructuredTool] = []

    for prefix, spec in servers.items():
        transport, auth = (spec.get("transport"), spec.get("auth")) if isinstance(spec, dict) else (spec, None)
        try:
            client = Client(transport, auth=auth) if auth else Client(transport)
            await stack.enter_async_context(client)
            mcp_tools = await client.list_tools()
        except Exception as e:
            print(f"[mcp] skipping server '{prefix}': {type(e).__name__}: {e}")
            continue

        for t in mcp_tools:
            tools.append(_wrap_tool(client, t, prefix, needs_approval=t.name in approval))
        print(f"[mcp] '{prefix}': loaded {len(mcp_tools)} tools")

    return tools
