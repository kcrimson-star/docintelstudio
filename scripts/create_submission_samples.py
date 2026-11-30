"""Create ready-to-present sample documents in demo_samples/ for live project evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import List

from PIL import Image, ImageDraw, ImageFilter
from pypdf import PdfReader, PdfWriter
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "demo_samples"


def _write_pdf(path: Path, lines: List[str]) -> None:
    c = canvas.Canvas(str(path), pagesize=letter)
    y = 750
    c.setFont("Helvetica", 11)
    for line in lines:
        c.drawString(50, y, line)
        y -= 20
    c.save()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    # 1. Primary Demo Invoice PDF (GSTIN + line items + tax + total + dates)
    _write_pdf(
        OUT / "01_sample_invoice.pdf",
        [
            "TAX INVOICE",
            "Invoice Number: INV-2026-901",
            "Vendor Name: Nexus Cloud Infrastructure Pvt Ltd",
            "Buyer Name: Apex Global University",
            "GSTIN: 27ABCDE1234F1Z5",
            "Invoice Date: 2026-11-15",
            "Due Date: 2026-12-15",
            "GPU Training Node qty 2 x 1500.00 = 3000.00",
            "Subtotal: INR 3000.00",
            "Tax Amount: INR 540.00",
            "Total Amount: INR 3540.00",
        ],
    )

    # 2. Scanned Image Invoice PNG (shows OCR + sharpness check)
    img = Image.new("RGB", (1050, 520), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    scan_lines = [
        "TAX INVOICE",
        "Invoice Number: INV-SCAN-302",
        "Vendor Name: Stellar Robotics Supplies",
        "Buyer Name: Apex Global University",
        "GSTIN: 29FGHIJ5678K1Z2",
        "Invoice Date: 2026-11-20",
        "Due Date: 2026-12-20",
        "Subtotal: INR 2000.00",
        "Tax Amount: INR 360.00",
        "Total Amount: INR 2360.00",
    ]
    y = 35
    for ln in scan_lines:
        draw.text((40, y), ln, fill=(0, 0, 0))
        y += 38
    img.save(OUT / "02_sample_scanned_invoice.png", format="PNG")

    # 3. Contract Version A & Version B (for live Contract Diff demo)
    _write_pdf(
        OUT / "03_contract_v1.pdf",
        [
            "MASTER SERVICES AGREEMENT",
            "Contract Title: AI Research Partnership MSA v1",
            "Party A: Nexus Cloud Infrastructure",
            "Party B: Apex Global University",
            "Effective Date: 2026-01-01",
            "1. Payment Terms",
            "Client shall pay all undisputed invoices within 30 days.",
            "2. Confidentiality",
            "Confidentiality obligations survive for 2 years after expiration.",
        ],
    )
    _write_pdf(
        OUT / "04_contract_v2.pdf",
        [
            "MASTER SERVICES AGREEMENT",
            "Contract Title: AI Research Partnership MSA v2",
            "Party A: Nexus Cloud Infrastructure",
            "Party B: Apex Global University",
            "Effective Date: 2026-01-01",
            "1. Payment Terms",
            "Client shall pay all undisputed invoices within 45 days.",
            "3. Liability Cap",
            "Total aggregate liability is capped at 12 months of fees paid.",
        ],
    )

    # 4. Negative Demo Samples (Password-protected PDF + Blurry scan)
    plain = OUT / "_tmp_plain.pdf"
    _write_pdf(plain, ["CONFIDENTIAL INVOICE", "Invoice Number: INV-LOCKED"])
    reader = PdfReader(str(plain))
    writer = PdfWriter()
    writer.add_page(reader.pages[0])
    writer.encrypt("demo123")
    with (OUT / "05_negative_encrypted.pdf").open("wb") as f:
        writer.write(f)
    plain.unlink(missing_ok=True)

    blurry = img.filter(ImageFilter.GaussianBlur(radius=6))
    blurry.save(OUT / "06_negative_blurry_scan.png", format="PNG")

    print(f"Created 6 submission demo files in {OUT}")


if __name__ == "__main__":
    main()
