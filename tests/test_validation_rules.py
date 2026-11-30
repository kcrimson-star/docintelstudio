"""Unit tests for Pydantic schemas, business validation rules, and dynamic schema registration."""

from __future__ import annotations

import pytest
from pydantic import Field, ValidationError

from app.schemas.bank_statement import BankStatementSchema
from app.schemas.base import BaseDocumentSchema
from app.schemas.contract import ContractSchema
from app.schemas.invoice import InvoiceSchema
from app.schemas.kyc_form import KYCFormSchema
from app.schemas.purchase_order import PurchaseOrderSchema
from app.schemas.registry import SchemaRegistry


def _valid_invoice_payload() -> dict:
    return {
        "invoice_number": "INV-2026-001",
        "vendor_name": "Acme Corp",
        "buyer_name": "Northstar Inc",
        "gstin": "27ABCDE1234F1Z5",
        "invoice_date": "2026-03-01",
        "due_date": "2026-03-31",
        "currency": "INR",
        "line_items": [
            {"description": "API Subscription", "quantity": 2, "unit_price": 500.0, "tax_rate": 18.0, "amount": 1000.0}
        ],
        "subtotal": 1000.0,
        "tax_amount": 180.0,
        "total_amount": 1180.0,
    }


def test_gstin_valid() -> None:
    model = InvoiceSchema.model_validate(_valid_invoice_payload())
    assert model.gstin == "27ABCDE1234F1Z5"


def test_gstin_invalid() -> None:
    payload = _valid_invoice_payload()
    payload["gstin"] = "INVALID_GSTIN_99"
    with pytest.raises(ValidationError, match="Invalid GSTIN format"):
        InvoiceSchema.model_validate(payload)


def test_invoice_total_amount_mismatch() -> None:
    payload = _valid_invoice_payload()
    payload["total_amount"] = 9999.0
    with pytest.raises(ValidationError, match="total_amount"):
        InvoiceSchema.model_validate(payload)


def test_invoice_line_item_amount_mismatch() -> None:
    payload = _valid_invoice_payload()
    payload["line_items"][0]["amount"] = 750.0
    with pytest.raises(ValidationError, match="quantity \\* unit_price"):
        InvoiceSchema.model_validate(payload)


def test_due_date_before_invoice_date() -> None:
    payload = _valid_invoice_payload()
    payload["invoice_date"] = "2026-04-10"
    payload["due_date"] = "2026-04-01"
    with pytest.raises(ValidationError, match="due_date"):
        InvoiceSchema.model_validate(payload)


def test_purchase_order_date_and_total_validation() -> None:
    with pytest.raises(ValidationError, match="expected_delivery_date"):
        PurchaseOrderSchema.model_validate(
            {
                "po_number": "PO-1",
                "buyer_name": "Buyer",
                "vendor_name": "Vendor",
                "order_date": "2026-05-10",
                "expected_delivery_date": "2026-05-01",
                "total_amount": 100.0,
            }
        )


def test_kyc_pan_invalid() -> None:
    with pytest.raises(ValidationError, match="Invalid PAN format"):
        KYCFormSchema.model_validate(
            {
                "applicant_name": "Jane Doe",
                "pan_number": "12345ABCDE",
                "id_document_type": "PAN Card",
                "id_document_number": "12345ABCDE",
            }
        )


def test_bank_statement_balance_reconciliation() -> None:
    with pytest.raises(ValidationError, match="closing_balance"):
        BankStatementSchema.model_validate(
            {
                "bank_name": "Test Bank",
                "account_holder": "Alice",
                "account_number_masked": "XXXX-1111",
                "statement_period_start": "2026-01-01",
                "statement_period_end": "2026-01-31",
                "opening_balance": 1000.0,
                "closing_balance": 5000.0,
                "transactions": [
                    {"txn_date": "2026-01-05", "description": "Deposit", "debit": 0.0, "credit": 500.0}
                ],
            }
        )


def test_contract_expiration_before_effective() -> None:
    with pytest.raises(ValidationError, match="expiration_date"):
        ContractSchema.model_validate(
            {
                "contract_title": "NDA",
                "party_a": "A",
                "party_b": "B",
                "effective_date": "2026-06-01",
                "expiration_date": "2026-05-01",
            }
        )


def test_dynamic_schema_registration() -> None:
    class CustomReceiptSchema(BaseDocumentSchema):
        doc_type_name = "receipt"
        merchant: str = Field(..., min_length=1)
        amount: float = Field(..., ge=0)

    reg = SchemaRegistry()
    reg.register("receipt", CustomReceiptSchema)
    assert reg.has("receipt")
    assert reg.get("receipt") is CustomReceiptSchema
    assert "loan_application" in reg.list_types()
