"""Purchase Order extraction schema."""

from __future__ import annotations

from datetime import date
from typing import ClassVar, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

from app.schemas.base import BaseDocumentSchema, validate_date_order, validate_gstin_string


class POLineItem(BaseModel):
    """Single purchase order line item."""

    description: str = Field(..., min_length=1, description="Ordered item description.")
    sku: Optional[str] = Field(default=None, description="Item SKU or part code.")
    quantity: float = Field(..., gt=0, description="Ordered quantity.")
    unit_price: float = Field(..., ge=0, description="Unit price.")
    amount: float = Field(..., ge=0, description="Line amount.")


class PurchaseOrderSchema(BaseDocumentSchema):
    """Structured schema for purchase orders."""

    doc_type_name: ClassVar[str] = "purchase_order"
    doc_type_description: ClassVar[str] = "Buyer purchase order authorizing vendor delivery of goods or services."
    field_guide: ClassVar[Dict[str, str]] = {
        "po_number": "Unique Purchase Order identifier (e.g., PO-2026-104).",
        "buyer_name": "Organization issuing the purchase order.",
        "vendor_name": "Supplier receiving the purchase order.",
        "gstin": "Vendor 15-character GSTIN if printed on the PO.",
        "order_date": "Date the PO was issued (YYYY-MM-DD).",
        "expected_delivery_date": "Promised or requested delivery date (YYYY-MM-DD), must be >= order_date.",
        "total_amount": "Total order value equal to sum(line_items) + tax_amount.",
    }

    po_number: str = Field(..., min_length=1, description="Purchase order number.")
    buyer_name: str = Field(..., min_length=1, description="Issuing buyer organization.")
    vendor_name: str = Field(..., min_length=1, description="Vendor/supplier name.")
    gstin: Optional[str] = Field(default=None, description="Optional vendor GSTIN.")
    order_date: date = Field(..., description="PO issue date.")
    expected_delivery_date: Optional[date] = Field(default=None, description="Expected delivery date.")
    currency: str = Field(default="INR", description="3-letter currency code.")
    line_items: List[POLineItem] = Field(default_factory=list, description="Ordered items.")
    tax_amount: float = Field(default=0.0, ge=0, description="Tax amount.")
    total_amount: float = Field(..., ge=0, description="Total purchase order amount.")

    @field_validator("gstin", mode="before")
    @classmethod
    def check_gstin(cls, v: Optional[str]) -> Optional[str]:
        return validate_gstin_string(v)

    @model_validator(mode="after")
    def validate_po_rules(self) -> "PurchaseOrderSchema":
        validate_date_order(self.order_date, self.expected_delivery_date, "order_date", "expected_delivery_date")
        if self.line_items:
            items_sum = round(sum(i.amount for i in self.line_items), 2)
            expected_total = round(items_sum + self.tax_amount, 2)
            if abs(self.total_amount - expected_total) > 0.05:
                raise ValueError(
                    f"total_amount ({self.total_amount}) must equal sum(line_items) ({items_sum}) + tax_amount ({self.tax_amount}) = {expected_total}."
                )
        return self
