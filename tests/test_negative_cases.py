"""Negative tests: blurred scans, wrong file types, password-protected PDFs, 100-page & >100-page PDFs."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFilter
from pypdf import PdfReader, PdfWriter
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from app.api.main import create_app
from app.ingestion.parser import (
    BlurredScanError,
    DocumentParser,
    PageLimitExceededError,
    PasswordProtectedPDFError,
    UnsupportedFileTypeError,
)
from app.pipeline.graph import DocumentIntelligencePipeline
from app.rag.vector_store import VectorExampleStore
from app.storage.database import DocumentRepository


def _create_pdf_with_pages(path: Path, num_pages: int, line_prefix: str = "Invoice Number: INV-100") -> None:
    c = canvas.Canvas(str(path), pagesize=letter)
    for i in range(num_pages):
        c.setFont("Helvetica", 11)
        if i == 0:
            c.drawString(50, 750, "TAX INVOICE")
            c.drawString(50, 730, line_prefix)
            c.drawString(50, 710, "Vendor Name: Large Doc Vendor")
            c.drawString(50, 690, "Invoice Date: 2026-02-01")
            c.drawString(50, 670, "Due Date: 2026-02-28")
            c.drawString(50, 650, "Total Amount: INR 500.00")
        else:
            c.drawString(50, 750, f"Appendix Page {i + 1} - Supplemental invoice details")
        c.showPage()
    c.save()


def test_negative_wrong_file_type(tmp_path: Path) -> None:
    bad_file = tmp_path / "payload.exe"
    bad_file.write_bytes(b"MZ_NOT_SUPPORTED")

    parser = DocumentParser()
    with pytest.raises(UnsupportedFileTypeError, match="Unsupported file type"):
        parser.parse(bad_file)


def test_negative_password_protected_pdf(tmp_path: Path) -> None:
    raw_pdf = tmp_path / "plain.pdf"
    enc_pdf = tmp_path / "encrypted.pdf"
    _create_pdf_with_pages(raw_pdf, 1)

    reader = PdfReader(str(raw_pdf))
    writer = PdfWriter()
    for page in reader.pages:
        writer.add_page(page)
    writer.encrypt("secret123")
    with enc_pdf.open("wb") as f:
        writer.write(f)

    parser = DocumentParser()
    with pytest.raises(PasswordProtectedPDFError, match="password-protected"):
        parser.parse(enc_pdf)


def test_negative_blurred_scan(tmp_path: Path) -> None:
    img = Image.new("RGB", (800, 300), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.text((40, 80), "TAX INVOICE #INV-BLUR Total 1000", fill=(0, 0, 0))
    blurred = img.filter(ImageFilter.GaussianBlur(radius=6))
    blur_path = tmp_path / "blurry_scan.png"
    blurred.save(blur_path)

    parser = DocumentParser()
    with pytest.raises(BlurredScanError, match="too blurry"):
        parser.parse(blur_path)


def test_100_page_pdf_handled_gracefully_and_over_100_rejected(tmp_path: Path) -> None:
    pdf_100 = tmp_path / "exact_100.pdf"
    _create_pdf_with_pages(pdf_100, 100)

    parser = DocumentParser()
    parsed = parser.parse(pdf_100, use_docling=False)
    assert parsed.page_count == 100
    assert parsed.time_per_page_seconds >= 0.0
    assert "TAX INVOICE" in parsed.raw_text

    pdf_101 = tmp_path / "too_many_101.pdf"
    _create_pdf_with_pages(pdf_101, 101)
    with pytest.raises(PageLimitExceededError, match="exceeding the limit"):
        parser.parse(pdf_101)


def test_api_negative_responses_no_crash(tmp_path: Path) -> None:
    db = tmp_path / "neg.db"
    repo = DocumentRepository(db)
    rag = VectorExampleStore(db)
    app = create_app(repo=repo, vector_store=rag, pipeline=DocumentIntelligencePipeline(vector_store=rag))
    client = TestClient(app)

    # Unsupported extension -> 400
    r1 = client.post("/upload", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert r1.status_code == 400

    # Password-protected PDF -> 422
    raw_pdf = tmp_path / "raw.pdf"
    enc_pdf = tmp_path / "enc.pdf"
    _create_pdf_with_pages(raw_pdf, 1)
    reader = PdfReader(str(raw_pdf))
    writer = PdfWriter()
    writer.add_page(reader.pages[0])
    writer.encrypt("pw")
    with enc_pdf.open("wb") as f:
        writer.write(f)

    r2 = client.post("/upload", files={"file": ("enc.pdf", enc_pdf.read_bytes(), "application/pdf")})
    assert r2.status_code == 422
    assert "password-protected" in r2.json()["detail"].lower()
