"""Invoice extraction schema with mandatory GSTIN, line-item total, and date validators."""

from __future__ import annotations

from datetime import date
from typing import ClassVar, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

from app.schemas.base import BaseDocumentSchema, validate_date_order, validate_gstin_string


class LineItem(BaseModel):
    """Single invoice line item."""

    description: str = Field(..., min_length=1, description="Item or service description.")
    quantity: float = Field(..., ge=0, description="Quantity billed.")
    unit_price: float = Field(..., ge=0, description="Price per unit before tax.")
    tax_rate: float = Field(default=0.0, ge=0, le=100, description="Tax percentage applied to this line.")
    amount: float = Field(..., ge=0, description="Line total amount (quantity * unit_price).")

    @model_validator(mode="after")
    def validate_line_amount(self) -> "LineItem":
        if self.quantity > 0 and self.unit_price > 0:
            expected = round(self.quantity * self.unit_price, 2)
            if abs(self.amount - expected) > 0.05:
                raise ValueError(
                    f"LineItem '{self.description}' amount ({self.amount}) != quantity * unit_price ({expected})."
                )
        return self


class InvoiceSchema(BaseDocumentSchema):
    """Structured schema for tax invoices and commercial invoices."""

    doc_type_name: ClassVar[str] = "invoice"
    doc_type_description: ClassVar[str] = "Commercial or GST tax invoice with vendor, line items, taxes, and payment dates."
    field_guide: ClassVar[Dict[str, str]] = {
        "invoice_number": "Unique invoice identifier (e.g., INV-2026-001). Do not confuse with PO number.",
        "vendor_name": "Legal name of the supplier/seller issuing the invoice.",
        "buyer_name": "Legal name of the billed customer or organization.",
        "gstin": "15-character supplier GST Identification Number matching ^[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z]$.",
        "invoice_date": "Date the invoice was issued (YYYY-MM-DD). Must be <= due_date.",
        "due_date": "Payment deadline date (YYYY-MM-DD). Must be >= invoice_date.",
        "currency": "3-letter ISO currency code such as INR, USD, EUR.",
        "line_items": "List of billed products/services extracted from the invoice table.",
        "subtotal": "Sum of line_items.amount before taxes.",
        "tax_amount": "Total GST/VAT/sales tax amount added on top of subtotal.",
        "total_amount": "Final payable amount. Must equal sum(line_items.amount) + tax_amount.",
    }

    invoice_number: str = Field(..., min_length=1, description="Unique invoice number.")
    vendor_name: str = Field(..., min_length=1, description="Supplier/vendor name.")
    buyer_name: Optional[str] = Field(default=None, description="Customer/buyer name.")
    gstin: Optional[str] = Field(default=None, description="15-character supplier GSTIN.")
    invoice_date: date = Field(..., description="Invoice issue date (YYYY-MM-DD).")
    due_date: Optional[date] = Field(default=None, description="Payment due date (YYYY-MM-DD).")
    currency: str = Field(default="INR", description="3-letter currency code.")
    line_items: List[LineItem] = Field(default_factory=list, description="Extracted invoice line items.")
    subtotal: Optional[float] = Field(default=None, ge=0, description="Pre-tax subtotal.")
    tax_amount: float = Field(default=0.0, ge=0, description="Total tax amount (CGST+SGST/IGST/VAT).")
    total_amount: float = Field(..., ge=0, description="Grand total payable amount.")

    @field_validator("gstin", mode="before")
    @classmethod
    def check_gstin(cls, v: Optional[str]) -> Optional[str]:
        return validate_gstin_string(v)

    @model_validator(mode="after")
    def validate_business_rules(self) -> "InvoiceSchema":
        validate_date_order(self.invoice_date, self.due_date, "invoice_date", "due_date")

        if self.line_items:
            items_sum = round(sum(item.amount for item in self.line_items), 2)
            if self.subtotal is not None and abs(self.subtotal - items_sum) > 0.05:
                raise ValueError(
                    f"subtotal ({self.subtotal}) does not match sum of line_items ({items_sum})."
                )
            expected_total = round(items_sum + self.tax_amount, 2)
            if abs(self.total_amount - expected_total) > 0.05:
                raise ValueError(
                    f"total_amount ({self.total_amount}) must equal sum(line_items) ({items_sum}) + tax_amount ({self.tax_amount}) = {expected_total}."
                )
        elif self.subtotal is not None:
            expected_total = round(self.subtotal + self.tax_amount, 2)
            if abs(self.total_amount - expected_total) > 0.05:
                raise ValueError(
                    f"total_amount ({self.total_amount}) must equal subtotal ({self.subtotal}) + tax_amount ({self.tax_amount}) = {expected_total}."
                )
        return self
