"""Generate 50 labelled golden documents (PDF, DOCX, PNG) and expected JSON under tests/golden/."""

from __future__ import annotations

import json
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Dict, List

import docx
from PIL import Image, ImageDraw
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _write_pdf(path: Path, lines: List[str]) -> None:
    c = canvas.Canvas(str(path), pagesize=letter)
    y = 750
    c.setFont("Helvetica", 11)
    for line in lines:
        if y < 60:
            c.showPage()
            c.setFont("Helvetica", 11)
            y = 750
        c.drawString(50, y, line[:100])
        y -= 18
    c.save()


def _write_docx(path: Path, lines: List[str], table_rows: List[List[str]] | None = None) -> None:
    d = docx.Document()
    for line in lines:
        d.add_paragraph(line)
    if table_rows:
        tbl = d.add_table(rows=len(table_rows), cols=len(table_rows[0]))
        for r_idx, row in enumerate(table_rows):
            for c_idx, val in enumerate(row):
                tbl.cell(r_idx, c_idx).text = str(val)
    d.save(str(path))


def _write_png(path: Path, lines: List[str]) -> None:
    img = Image.new("RGB", (1100, 750), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    y = 30
    for line in lines:
        draw.text((35, y), line, fill=(0, 0, 0))
        y += 28
    img.save(str(path), format="PNG")


def generate_golden_dataset(output_dir: Path | None = None) -> Path:
    out_dir = output_dir or (ROOT / "tests" / "golden")
    docs_dir = out_dir / "documents"
    docs_dir.mkdir(parents=True, exist_ok=True)

    manifest: List[Dict[str, Any]] = []
    base_date = date(2026, 1, 10)

    # 15 Invoices (10 PDF, 3 DOCX, 2 PNG)
    for i in range(15):
        inv_date = base_date + timedelta(days=i * 3)
        due_date = inv_date + timedelta(days=30)
        qty = float(i + 1)
        unit_price = 100.0 + i * 25.0
        amount = round(qty * unit_price, 2)
        tax = round(amount * 0.18, 2)
        total = round(amount + tax, 2)
        gstin = f"27ABCDE{1000 + i:04d}F1Z5"
        inv_no = f"INV-2026-{i + 1:03d}"
        vendor = f"Acme Cloud Pvt Ltd {i + 1}"
        buyer = f"Northstar Retail {i + 1}"

        lines = [
            "TAX INVOICE",
            f"Invoice Number: {inv_no}",
            f"Vendor Name: {vendor}",
            f"Buyer Name: {buyer}",
            f"GSTIN: {gstin}",
            f"Invoice Date: {inv_date.isoformat()}",
            f"Due Date: {due_date.isoformat()}",
            f"Cloud Compute License qty {int(qty)} x {unit_price:.2f} = {amount:.2f}",
            f"Subtotal: INR {amount:.2f}",
            f"Tax Amount: INR {tax:.2f}",
            f"Total Amount: INR {total:.2f}",
        ]
        expected = {
            "invoice_number": inv_no,
            "vendor_name": vendor,
            "buyer_name": buyer,
            "gstin": gstin,
            "invoice_date": inv_date.isoformat(),
            "due_date": due_date.isoformat(),
            "currency": "INR",
            "line_items": [
                {
                    "description": "Cloud Compute License",
                    "quantity": qty,
                    "unit_price": unit_price,
                    "tax_rate": 0.0,
                    "amount": amount,
                }
            ],
            "subtotal": amount,
            "tax_amount": tax,
            "total_amount": total,
        }

        if i < 10:
            fpath = docs_dir / f"invoice_{i:02d}.pdf"
            _write_pdf(fpath, lines)
        elif i < 13:
            fpath = docs_dir / f"invoice_{i:02d}.docx"
            _write_docx(
                fpath,
                lines[:7] + lines[8:],
                table_rows=[
                    ["Description", "Qty", "Unit Price", "Amount"],
                    ["Cloud Compute License", str(int(qty)), f"{unit_price:.2f}", f"{amount:.2f}"],
                ],
            )
        else:
            fpath = docs_dir / f"invoice_{i:02d}.png"
            _write_png(fpath, lines)

        manifest.append(
            {
                "id": f"golden_invoice_{i:02d}",
                "file": str(fpath.relative_to(out_dir)).replace("\\", "/"),
                "doc_type": "invoice",
                "expected": expected,
            }
        )

    # 10 Purchase Orders (7 PDF, 3 DOCX)
    for i in range(10):
        order_date = base_date + timedelta(days=i * 2)
        deliv_date = order_date + timedelta(days=14)
        qty = float(i + 2)
        unit_price = 250.0 + i * 10.0
        amount = round(qty * unit_price, 2)
        tax = round(amount * 0.12, 2)
        total = round(amount + tax, 2)
        po_no = f"PO-2026-{i + 101:03d}"
        buyer = f"Zenith Logistics {i + 1}"
        vendor = f"Apex Hardware Supply {i + 1}"
        gstin = f"29FGHIJ{2000 + i:04d}K1Z2"

        lines = [
            "PURCHASE ORDER",
            f"PO Number: {po_no}",
            f"Buyer Name: {buyer}",
            f"Vendor Name: {vendor}",
            f"GSTIN: {gstin}",
            f"Order Date: {order_date.isoformat()}",
            f"Expected Delivery Date: {deliv_date.isoformat()}",
            f"Industrial Barcode Scanner qty {int(qty)} x {unit_price:.2f} = {amount:.2f}",
            f"Tax Amount: INR {tax:.2f}",
            f"Total Amount: INR {total:.2f}",
        ]
        expected = {
            "po_number": po_no,
            "buyer_name": buyer,
            "vendor_name": vendor,
            "gstin": gstin,
            "order_date": order_date.isoformat(),
            "expected_delivery_date": deliv_date.isoformat(),
            "currency": "INR",
            "line_items": [
                {
                    "description": "Industrial Barcode Scanner",
                    "sku": None,
                    "quantity": qty,
                    "unit_price": unit_price,
                    "amount": amount,
                }
            ],
            "tax_amount": tax,
            "total_amount": total,
        }
        if i < 7:
            fpath = docs_dir / f"po_{i:02d}.pdf"
            _write_pdf(fpath, lines)
        else:
            fpath = docs_dir / f"po_{i:02d}.docx"
            _write_docx(
                fpath,
                lines[:7] + lines[8:],
                table_rows=[
                    ["Description", "Qty", "Unit Price", "Amount"],
                    ["Industrial Barcode Scanner", str(int(qty)), f"{unit_price:.2f}", f"{amount:.2f}"],
                ],
            )
        manifest.append(
            {
                "id": f"golden_po_{i:02d}",
                "file": str(fpath.relative_to(out_dir)).replace("\\", "/"),
                "doc_type": "purchase_order",
                "expected": expected,
            }
        )

    # 10 Contracts (6 PDF, 4 DOCX)
    for i in range(10):
        eff = base_date + timedelta(days=i * 5)
        exp = eff + timedelta(days=365)
        title = f"Master Services Agreement {i + 1}"
        c_no = f"MSA-2026-{i + 1:03d}"
        party_a = f"Vertex AI Corp {i + 1}"
        party_b = f"Horizon Bank {i + 1}"
        lines = [
            "MASTER SERVICES AGREEMENT",
            f"Contract Title: {title}",
            f"Contract Number: {c_no}",
            f"Party A: {party_a}",
            f"Party B: {party_b}",
            f"Effective Date: {eff.isoformat()}",
            f"Expiration Date: {exp.isoformat()}",
            "Governing Law: State of Delaware",
            f"Contract Value: USD {50000 + i * 1000:.2f}",
            "1. Payment Terms",
            "Client shall pay invoices within 30 days of receipt.",
            "2. Confidentiality",
            "Both parties agree to protect confidential information for 3 years.",
        ]
        expected = {
            "contract_title": title,
            "contract_number": c_no,
            "party_a": party_a,
            "party_b": party_b,
            "effective_date": eff.isoformat(),
            "expiration_date": exp.isoformat(),
            "governing_law": "State of Delaware",
            "contract_value": float(50000 + i * 1000),
            "currency": "USD",
            "clauses": [
                {
                    "clause_id": "1",
                    "title": "Payment Terms",
                    "category": "payment",
                    "summary": "Client shall pay invoices within 30 days of receipt.",
                    "text": "Client shall pay invoices within 30 days of receipt.",
                    "risk_level": "low",
                },
                {
                    "clause_id": "2",
                    "title": "Confidentiality",
                    "category": "confidentiality",
                    "summary": "Both parties agree to protect confidential information for 3 years.",
                    "text": "Both parties agree to protect confidential information for 3 years.",
                    "risk_level": "low",
                },
            ],
        }
        fpath = docs_dir / (f"contract_{i:02d}.pdf" if i < 6 else f"contract_{i:02d}.docx")
        if i < 6:
            _write_pdf(fpath, lines)
        else:
            _write_docx(fpath, lines)
        manifest.append(
            {
                "id": f"golden_contract_{i:02d}",
                "file": str(fpath.relative_to(out_dir)).replace("\\", "/"),
                "doc_type": "contract",
                "expected": expected,
            }
        )

    # 8 KYC Forms (PDF)
    for i in range(8):
        pan = f"ABCDE{1230 + i:04d}F"
        name = f"Aarav Sharma {i + 1}"
        dob = date(1990, 1, 10) + timedelta(days=i * 30)
        lines = [
            "KNOW YOUR CUSTOMER (KYC) FORM",
            f"Applicant Name: {name}",
            f"Date of Birth: {dob.isoformat()}",
            f"PAN Number: {pan}",
            "ID Document Type: PAN Card",
            f"ID Document Number: {pan}",
            f"Address: {100 + i} MG Road Bengaluru",
            f"Email: aarav{i + 1}@example.com",
            f"Phone: +91 98765432{10 + i:02d}",
        ]
        expected = {
            "applicant_name": name,
            "entity_name": None,
            "date_of_birth": dob.isoformat(),
            "pan_number": pan,
            "gstin": None,
            "id_document_type": "PAN Card",
            "id_document_number": pan,
            "address": f"{100 + i} MG Road Bengaluru",
            "email": f"aarav{i + 1}@example.com",
            "phone": f"+91 98765432{10 + i:02d}",
        }
        fpath = docs_dir / f"kyc_{i:02d}.pdf"
        _write_pdf(fpath, lines)
        manifest.append(
            {
                "id": f"golden_kyc_{i:02d}",
                "file": str(fpath.relative_to(out_dir)).replace("\\", "/"),
                "doc_type": "kyc_form",
                "expected": expected,
            }
        )

    # 7 Bank Statements (DOCX with ledger tables)
    for i in range(7):
        start_d = base_date + timedelta(days=i * 7)
        end_d = start_d + timedelta(days=28)
        opening = 10000.0 + i * 500.0
        credit = 2500.0
        debit = 1200.0
        closing = round(opening + credit - debit, 2)
        bank = f"Meridian National Bank {i + 1}"
        holder = f"Orion Enterprises {i + 1}"
        acct = f"XXXX-98{10 + i:02d}"
        lines = [
            "BANK STATEMENT",
            f"Bank Name: {bank}",
            f"Account Holder: {holder}",
            f"Account Number: {acct}",
            "IFSC Code: MERI0001234",
            f"Statement Period Start: {start_d.isoformat()}",
            f"Statement Period End: {end_d.isoformat()}",
            f"Opening Balance: INR {opening:.2f}",
            f"Closing Balance: INR {closing:.2f}",
        ]
        tbl = [
            ["Date", "Description", "Debit", "Credit", "Balance"],
            [(start_d + timedelta(days=2)).isoformat(), "Client Wire Deposit", "0.00", f"{credit:.2f}", f"{opening + credit:.2f}"],
            [(start_d + timedelta(days=5)).isoformat(), "Cloud Infra Debit", f"{debit:.2f}", "0.00", f"{closing:.2f}"],
        ]
        expected = {
            "bank_name": bank,
            "account_holder": holder,
            "account_number_masked": acct,
            "ifsc_code": "MERI0001234",
            "statement_period_start": start_d.isoformat(),
            "statement_period_end": end_d.isoformat(),
            "currency": "INR",
            "opening_balance": opening,
            "closing_balance": closing,
            "transactions": [
                {
                    "txn_date": (start_d + timedelta(days=2)).isoformat(),
                    "description": "Client Wire Deposit",
                    "debit": 0.0,
                    "credit": credit,
                    "balance": opening + credit,
                },
                {
                    "txn_date": (start_d + timedelta(days=5)).isoformat(),
                    "description": "Cloud Infra Debit",
                    "debit": debit,
                    "credit": 0.0,
                    "balance": closing,
                },
            ],
        }
        fpath = docs_dir / f"bank_{i:02d}.docx"
        _write_docx(fpath, lines, table_rows=tbl)
        manifest.append(
            {
                "id": f"golden_bank_{i:02d}",
                "file": str(fpath.relative_to(out_dir)).replace("\\", "/"),
                "doc_type": "bank_statement",
                "expected": expected,
            }
        )

    assert len(manifest) == 50, f"Expected 50 golden documents, got {len(manifest)}"
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path


if __name__ == "__main__":
    p = generate_golden_dataset()
    print(f"Generated 50 golden documents at {p}")
