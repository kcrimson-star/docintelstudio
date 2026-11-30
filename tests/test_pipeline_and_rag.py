"""Tests for LangGraph self-correction retry loop, M4 sqlite-vec/FAISS RAG, confidence scores, and multi-format parsing."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import docx
from PIL import Image, ImageDraw
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from app.ingestion.parser import DocumentParser
from app.pipeline.graph import DocumentIntelligencePipeline
from app.rag.vector_store import VectorExampleStore


def test_langgraph_self_correction_retry_loop(tmp_path: Path) -> None:
    """Simulate LLM returning invalid GSTIN + mismatched total on attempt 0, then correcting on retry."""
    pdf_path = tmp_path / "retry_invoice.pdf"
    c = canvas.Canvas(str(pdf_path), pagesize=letter)
    c.drawString(50, 750, "TAX INVOICE")
    c.drawString(50, 730, "Invoice Number: INV-RETRY-01")
    c.drawString(50, 710, "Vendor Name: Retry Cloud Ltd")
    c.drawString(50, 690, "GSTIN: 27ABCDE1234F1Z5")
    c.drawString(50, 670, "Invoice Date: 2026-03-01")
    c.drawString(50, 650, "Due Date: 2026-03-15")
    c.drawString(50, 630, "Total Amount: INR 1180.00")
    c.save()

    attempts: List[List[str]] = []

    def mock_hook(
        doc_type: str,
        raw_text: str,
        tables: List[Dict[str, Any]],
        rag_context: Dict[str, Any],
        validation_errors: List[str],
        retry_count: int,
    ) -> Dict[str, Any]:
        attempts.append(list(validation_errors))
        if retry_count == 0:
            # Deliberately invalid GSTIN and wrong total_amount
            return {
                "invoice_number": "INV-RETRY-01",
                "vendor_name": "Retry Cloud Ltd",
                "gstin": "BAD_GSTIN",
                "invoice_date": "2026-03-01",
                "due_date": "2026-03-15",
                "line_items": [
                    {"description": "Hosting", "quantity": 1, "unit_price": 1000.0, "tax_rate": 18.0, "amount": 1000.0}
                ],
                "subtotal": 1000.0,
                "tax_amount": 180.0,
                "total_amount": 999.0,
            }
        # Self-corrected using validation_errors feedback
        return {
            "invoice_number": "INV-RETRY-01",
            "vendor_name": "Retry Cloud Ltd",
            "gstin": "27ABCDE1234F1Z5",
            "invoice_date": "2026-03-01",
            "due_date": "2026-03-15",
            "line_items": [
                {"description": "Hosting", "quantity": 1, "unit_price": 1000.0, "tax_rate": 18.0, "amount": 1000.0}
            ],
            "subtotal": 1000.0,
            "tax_amount": 180.0,
            "total_amount": 1180.0,
        }

    rag = VectorExampleStore(db_path=tmp_path / "rag.db")
    pipeline = DocumentIntelligencePipeline(vector_store=rag, extractor_hook=mock_hook)
    state = pipeline.run_on_file(str(pdf_path), use_docling=False, max_retries=3)

    assert len(attempts) == 2
    assert attempts[0] == []
    assert any("gstin" in err.lower() for err in attempts[1])
    assert state["validation_errors"] == []
    assert state["retry_count"] == 1
    assert state["extracted_data"]["gstin"] == "27ABCDE1234F1Z5"
    assert state["extracted_data"]["total_amount"] == 1180.0
    assert state["field_confidences"]["gstin"] >= 0.85
    assert state["time_per_page_seconds"] >= 0.0


def test_rag_sqlite_vec_and_faiss_learning(tmp_path: Path) -> None:
    db_path = tmp_path / "vec.db"
    store_vec = VectorExampleStore(db_path=db_path, backend="sqlite_vec")
    store_vec.add_corrected_example(
        doc_type="invoice",
        raw_document_context="TAX INVOICE Acme Cloud Pvt Ltd GSTIN 27ABCDE1234F1Z5 Total 1180",
        corrected_json={"invoice_number": "INV-LEARN-1", "total_amount": 1180.0},
    )

    ctx = store_vec.retrieve_extraction_context("invoice", "Acme Cloud Pvt Ltd GSTIN Total 1180")
    assert len(ctx["examples"]) == 1
    assert ctx["examples"][0]["corrected_json"]["invoice_number"] == "INV-LEARN-1"
    assert len(ctx["field_definitions"]) >= 3

    store_faiss = VectorExampleStore(db_path=db_path, backend="faiss")
    ctx_faiss = store_faiss.retrieve_extraction_context("invoice", "Acme Cloud Pvt Ltd")
    assert len(ctx_faiss["examples"]) == 1


def test_multiformat_docx_and_crisp_png_parsing(tmp_path: Path) -> None:
    # DOCX with table
    docx_path = tmp_path / "sample_inv.docx"
    d = docx.Document()
    d.add_paragraph("TAX INVOICE")
    d.add_paragraph("Invoice Number: INV-DOCX-77")
    d.add_paragraph("Vendor Name: Docx Systems")
    d.add_paragraph("GSTIN: 27ABCDE1234F1Z5")
    d.add_paragraph("Invoice Date: 2026-05-01")
    d.add_paragraph("Due Date: 2026-05-31")
    tbl = d.add_table(rows=2, cols=4)
    for idx, h in enumerate(["Description", "Qty", "Unit Price", "Amount"]):
        tbl.cell(0, idx).text = h
    for idx, v in enumerate(["Consulting", "2", "500.00", "1000.00"]):
        tbl.cell(1, idx).text = v
    d.add_paragraph("Tax Amount: INR 180.00")
    d.add_paragraph("Total Amount: INR 1180.00")
    d.save(str(docx_path))

    # Crisp PNG image
    png_path = tmp_path / "sample_inv.png"
    img = Image.new("RGB", (1000, 500), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    for y, line in [
        (30, "TAX INVOICE"),
        (70, "Invoice Number: INV-PNG-88"),
        (110, "Vendor Name: Pixel Print Co"),
        (150, "Invoice Date: 2026-05-02"),
        (190, "Total Amount: INR 500.00"),
    ]:
        draw.text((30, y), line, fill=(0, 0, 0))
    img.save(png_path)

    parser = DocumentParser()
    parsed_docx = parser.parse(docx_path, use_docling=False)
    assert parsed_docx.file_type == "docx"
    assert len(parsed_docx.tables) == 1
    assert "INV-DOCX-77" in parsed_docx.raw_text

    parsed_png = parser.parse(png_path, use_docling=False)
    assert parsed_png.file_type == "png"
    assert parsed_png.quality_metrics["laplacian_variance"] > 15.0
    assert len(parsed_png.page_images_b64) == 1
