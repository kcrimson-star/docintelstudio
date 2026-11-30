"""MCP Protocol tests exercising classify_document, extract_fields, and list_schemas via mcp.Client."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from mcp import Client, StdioServerParameters

ROOT = Path(__file__).resolve().parents[1]


def _extract_tool_payload(result) -> object:
    if getattr(result, "structuredContent", None) is not None:
        sc = result.structuredContent
        return sc.get("result", sc) if isinstance(sc, dict) else sc
    text_parts = [c.text for c in (result.content or []) if hasattr(c, "text")]
    joined = "\n".join(text_parts).strip()
    try:
        return json.loads(joined)
    except json.JSONDecodeError:
        return joined


@pytest.mark.asyncio
async def test_mcp_protocol_tools_via_stdio() -> None:
    server_params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "app.mcp_server.server"],
        cwd=str(ROOT),
    )

    async with Client(server_params) as client:
        tools_res = await client.list_tools()
        tool_names = {t.name for t in tools_res.tools}
        assert {"classify_document", "extract_fields", "list_schemas"}.issubset(tool_names)

        # 1. Test list_schemas
        schemas_res = await client.call_tool("list_schemas", {})
        schemas_payload = _extract_tool_payload(schemas_res)
        assert isinstance(schemas_payload, dict)
        schemas_data = schemas_payload["schemas"]
        assert isinstance(schemas_data, list)
        registered_types = {s["doc_type"] for s in schemas_data}
        assert "invoice" in registered_types
        assert "contract" in registered_types

        # 2. Test classify_document
        sample_invoice_text = (
            "TAX INVOICE\n"
            "Invoice Number: INV-MCP-42\n"
            "Vendor Name: MCP Cloud Corp\n"
            "GSTIN: 27ABCDE1234F1Z5\n"
            "Invoice Date: 2026-03-01\n"
            "Due Date: 2026-03-31\n"
            "Support Plan qty 1 x 1000.00 = 1000.00\n"
            "Tax Amount: INR 180.00\n"
            "Total Amount: INR 1180.00\n"
        )
        cls_res = await client.call_tool("classify_document", {"text": sample_invoice_text})
        cls_data = _extract_tool_payload(cls_res)
        assert isinstance(cls_data, dict)
        assert cls_data["doc_type"] == "invoice"
        assert 0.0 < cls_data["confidence"] <= 1.0

        # 3. Test extract_fields
        ext_res = await client.call_tool("extract_fields", {"text": sample_invoice_text, "doc_type": "auto"})
        ext_data = _extract_tool_payload(ext_res)
        assert isinstance(ext_data, dict)
        assert ext_data["doc_type"] == "invoice"
        assert ext_data["validation_errors"] == []
        assert ext_data["extracted_data"]["invoice_number"] == "INV-MCP-42"
        assert ext_data["extracted_data"]["total_amount"] == 1180.0
        assert "invoice_number" in ext_data["field_confidences"]
