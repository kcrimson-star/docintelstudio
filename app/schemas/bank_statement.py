"""Bank statement extraction schema with balance reconciliation validation."""

from __future__ import annotations

from datetime import date
from typing import ClassVar, Dict, List, Optional

from pydantic import BaseModel, Field, model_validator

from app.schemas.base import BaseDocumentSchema, validate_date_order


class BankTransaction(BaseModel):
    """Single bank ledger transaction row."""

    txn_date: date = Field(..., description="Transaction posting date.")
    description: str = Field(..., min_length=1, description="Narration or counterparty description.")
    debit: float = Field(default=0.0, ge=0, description="Withdrawal/debit amount.")
    credit: float = Field(default=0.0, ge=0, description="Deposit/credit amount.")
    balance: Optional[float] = Field(default=None, description="Running balance after transaction.")


class BankStatementSchema(BaseDocumentSchema):
    """Structured schema for bank account statements."""

    doc_type_name: ClassVar[str] = "bank_statement"
    doc_type_description: ClassVar[str] = "Periodic bank account statement with opening/closing balances and transactions."
    field_guide: ClassVar[Dict[str, str]] = {
        "bank_name": "Issuing financial institution name.",
        "account_holder": "Account owner name.",
        "account_number_masked": "Masked account number (e.g., XXXX-1234).",
        "statement_period_start": "Start date of statement period.",
        "statement_period_end": "End date of statement period (>= statement_period_start).",
        "opening_balance": "Account balance at the start of the period.",
        "closing_balance": "Account balance at the end of the period; equals opening + credits - debits.",
    }

    bank_name: str = Field(..., min_length=1, description="Bank name.")
    account_holder: str = Field(..., min_length=1, description="Account holder name.")
    account_number_masked: str = Field(..., min_length=1, description="Masked account number.")
    ifsc_code: Optional[str] = Field(default=None, description="Bank branch IFSC or routing code.")
    statement_period_start: date = Field(..., description="Statement start date.")
    statement_period_end: date = Field(..., description="Statement end date.")
    currency: str = Field(default="INR", description="3-letter currency code.")
    opening_balance: float = Field(..., description="Opening balance.")
    closing_balance: float = Field(..., description="Closing balance.")
    transactions: List[BankTransaction] = Field(default_factory=list, description="Statement ledger transactions.")

    @model_validator(mode="after")
    def validate_statement(self) -> "BankStatementSchema":
        validate_date_order(
            self.statement_period_start,
            self.statement_period_end,
            "statement_period_start",
            "statement_period_end",
        )
        if self.transactions:
            total_credit = sum(t.credit for t in self.transactions)
            total_debit = sum(t.debit for t in self.transactions)
            expected_closing = round(self.opening_balance + total_credit - total_debit, 2)
            if abs(self.closing_balance - expected_closing) > 0.05:
                raise ValueError(
                    f"closing_balance ({self.closing_balance}) != opening_balance ({self.opening_balance}) + credits ({total_credit}) - debits ({total_debit}) = {expected_closing}."
                )
        return self
