"""End-to-end FastAPI tests covering upload, approval learning, batch, export, contract diff, and ERP stub."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from app.api.main import create_app
from app.config import settings
from app.pipeline.graph import DocumentIntelligencePipeline
from app.rag.vector_store import VectorExampleStore
from app.storage.database import DocumentRepository


def _make_pdf(path: Path, lines: list[str]) -> None:
    c = canvas.Canvas(str(path), pagesize=letter)
    y = 750
    for line in lines:
        c.drawString(50, y, line)
        y -= 20
    c.save()


def test_fastapi_full_workflow(tmp_path: Path) -> None:
    db_path = tmp_path / "api_test.db"
    repo = DocumentRepository(db_path)
    rag = VectorExampleStore(db_path)
    pipeline = DocumentIntelligencePipeline(vector_store=rag)
    app = create_app(repo=repo, vector_store=rag, pipeline=pipeline)
    client = TestClient(app)

    # Health & Schemas
    assert client.get("/health").status_code == 200
    schemas_resp = client.get("/schemas")
    assert schemas_resp.status_code == 200
    doc_types = [s["doc_type"] for s in schemas_resp.json()["schemas"]]
    assert {"invoice", "purchase_order", "contract", "kyc_form", "bank_statement"}.issubset(set(doc_types))

    # Upload invoice PDF
    inv_pdf = tmp_path / "inv.pdf"
    _make_pdf(
        inv_pdf,
        [
            "TAX INVOICE",
            "Invoice Number: INV-API-001",
            "Vendor Name: CloudScale Pvt Ltd",
            "GSTIN: 27ABCDE1234F1Z5",
            "Invoice Date: 2026-04-01",
            "Due Date: 2026-04-30",
            "GPU Compute qty 2 x 500.00 = 1000.00",
            "Subtotal: INR 1000.00",
            "Tax Amount: INR 180.00",
            "Total Amount: INR 1180.00",
        ],
    )
    up_resp = client.post("/upload", files={"file": ("inv.pdf", inv_pdf.read_bytes(), "application/pdf")})
    assert up_resp.status_code == 200
    doc = up_resp.json()
    doc_id = doc["id"]
    assert doc["doc_type"] == "invoice"
    assert doc["extracted_data"]["invoice_number"] == "INV-API-001"
    assert doc["extracted_data"]["total_amount"] == 1180.0
    assert doc["time_per_page_seconds"] >= 0.0

    # Approve & verify M4 learning
    corrected = dict(doc["extracted_data"])
    corrected["vendor_name"] = "CloudScale Solutions Pvt Ltd"
    app_resp = client.post(f"/documents/{doc_id}/approve", json={"corrected_data": corrected})
    assert app_resp.status_code == 200
    assert app_resp.json()["status"] == "approved"
    assert len(repo.list_correction_examples("invoice")) == 1
    assert len(rag.search("CloudScale", doc_type="invoice", kind="example")) == 1

    # Exports: JSON, CSV, XLSX
    for fmt in ("json", "csv", "xlsx"):
        exp = client.get(f"/documents/{doc_id}/export/{fmt}")
        assert exp.status_code == 200
        assert len(exp.content) > 20
        if fmt == "json":
            parsed_json = json.loads(exp.content.decode("utf-8"))
            assert parsed_json["data"]["vendor_name"] == "CloudScale Solutions Pvt Ltd"

    # ERP Integration Stub
    erp = client.post(f"/integrations/push_erp/{doc_id}", json={"target_system": "google_sheets"})
    assert erp.status_code == 200
    assert erp.json()["payload"]["invoice_number"] == "INV-API-001"

    # Batch processing
    batch_dir = tmp_path / "batch_in"
    batch_dir.mkdir()
    _make_pdf(
        batch_dir / "po1.pdf",
        [
            "PURCHASE ORDER",
            "PO Number: PO-BATCH-1",
            "Buyer Name: Buyer Co",
            "Vendor Name: Vendor Co",
            "Order Date: 2026-04-05",
            "Expected Delivery Date: 2026-04-20",
            "Total Amount: INR 500.00",
        ],
    )
    batch_resp = client.post("/batch", json={"directory": str(batch_dir)})
    assert batch_resp.status_code == 200
    assert batch_resp.json()["succeeded"] == 1

    # Compare Contracts bonus endpoint
    ca = tmp_path / "contract_a.pdf"
    cb = tmp_path / "contract_b.pdf"
    _make_pdf(
        ca,
        [
            "MASTER SERVICES AGREEMENT",
            "Contract Title: MSA v1",
            "Party A: Alpha Corp",
            "Party B: Beta LLC",
            "Effective Date: 2026-01-01",
            "1. Payment Terms",
            "Invoices are due within 30 days.",
            "2. Confidentiality",
            "Confidentiality survives for 2 years.",
        ],
    )
    _make_pdf(
        cb,
        [
            "MASTER SERVICES AGREEMENT",
            "Contract Title: MSA v2",
            "Party A: Alpha Corp",
            "Party B: Beta LLC",
            "Effective Date: 2026-01-01",
            "1. Payment Terms",
            "Invoices are due within 45 days.",
            "3. Liability Cap",
            "Total liability is capped at 12 months fees.",
        ],
    )
    diff_resp = client.post(
        "/compare_contracts",
        files={
            "file_a": ("contract_a.pdf", ca.read_bytes(), "application/pdf"),
            "file_b": ("contract_b.pdf", cb.read_bytes(), "application/pdf"),
        },
    )
    assert diff_resp.status_code == 200
    diff_data = diff_resp.json()
    assert diff_data["total_changed"] == 3
    assert len(diff_data["modified"]) == 1
    assert len(diff_data["added"]) == 1
    assert len(diff_data["removed"]) == 1

    # Unified Web Console & Built-in MCP Playground Endpoints
    console_resp = client.get("/")
    assert console_resp.status_code == 200
    assert "DocIntel Studio" in console_resp.text

    mcp_tools = client.get("/mcp/tools")
    assert mcp_tools.status_code == 200
    assert {"classify_document", "extract_fields", "list_schemas"}.issubset(
        {t["name"] for t in mcp_tools.json()["tools"]}
    )

    mcp_call = client.post("/mcp/call", json={"tool": "list_schemas", "arguments": {}})
    assert mcp_call.status_code == 200
    assert mcp_call.json()["result"]["count"] >= 5


def test_llm_settings_endpoints(tmp_path: Path) -> None:
    db_path = tmp_path / "settings_test.db"
    env_file = tmp_path / ".env"
    repo = DocumentRepository(db_path)
    rag = VectorExampleStore(db_path)
    pipeline = DocumentIntelligencePipeline(vector_store=rag)
    app = create_app(repo=repo, vector_store=rag, pipeline=pipeline, env_path=env_file)
    client = TestClient(app)

    orig_provider = settings.doc_intel_llm_provider
    orig_groq = settings.groq_api_key
    orig_groq_model = settings.groq_model
    orig_ant = settings.anthropic_api_key
    orig_oai = settings.openai_api_key
    try:
        res_groq = client.post(
            "/settings/llm",
            json={
                "provider": "auto",
                "groq_api_key": "gsk_test_groq_key_9876",
                "groq_model": "qwen/qwen3.8-27b",
            },
        )
        assert res_groq.status_code == 200
        gbody = res_groq.json()
        assert gbody["active_provider"] == "groq"
        assert gbody["active_model"] == "qwen/qwen3.8-27b"
        assert gbody["has_groq_key"] is True
        assert gbody["groq_key_preview"] == "gsk_...9876"
        assert "gsk_test_groq_key_9876" not in json.dumps(gbody)
        assert "GROQ_API_KEY=gsk_test_groq_key_9876" in env_file.read_text(encoding="utf-8")

        res = client.post(
            "/settings/llm",
            json={
                "provider": "anthropic",
                "anthropic_api_key": "sk-ant-test-secret-1234",
            },
        )
        assert res.status_code == 200
        body = res.json()
        assert body["active_provider"] == "anthropic"
        assert body["has_anthropic_key"] is True
        assert body["anthropic_key_preview"] == "sk-a...1234"
        assert "sk-ant-test-secret-1234" not in json.dumps(body)
        assert "ANTHROPIC_API_KEY=sk-ant-test-secret-1234" in env_file.read_text(encoding="utf-8")

        cleared = client.post(
            "/settings/llm",
            json={
                "provider": "auto",
                "clear_groq_key": True,
                "clear_anthropic_key": True,
                "clear_openai_key": True,
            },
        )
        assert cleared.status_code == 200
        assert cleared.json()["has_groq_key"] is False
        assert cleared.json()["has_anthropic_key"] is False

        bad = client.post("/settings/llm", json={"provider": "unknown_backend"})
        assert bad.status_code == 400
    finally:
        settings.doc_intel_llm_provider = orig_provider
        settings.groq_api_key = orig_groq
        settings.groq_model = orig_groq_model
        settings.anthropic_api_key = orig_ant
        settings.openai_api_key = orig_oai
