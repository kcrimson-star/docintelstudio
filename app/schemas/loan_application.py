"""Loan application schema demonstrating dynamic schema extension."""

from __future__ import annotations

from datetime import date
from typing import ClassVar, Dict, Optional

from pydantic import Field

from app.schemas.base import BaseDocumentSchema


class LoanApplicationSchema(BaseDocumentSchema):
    """Structured schema for consumer or SME loan applications."""

    doc_type_name: ClassVar[str] = "loan_application"
    doc_type_description: ClassVar[str] = "Credit or loan application form capturing income, requested principal, and tenure."
    field_guide: ClassVar[Dict[str, str]] = {
        "application_id": "Unique loan application reference number.",
        "applicant_name": "Full legal name of the borrower.",
        "annual_income": "Gross annual income declared by the applicant.",
        "requested_amount": "Principal loan amount requested.",
        "tenure_months": "Repayment duration in months.",
    }

    application_id: str = Field(..., min_length=1, description="Loan application ID.")
    applicant_name: str = Field(..., min_length=1, description="Borrower full name.")
    employer_name: Optional[str] = Field(default=None, description="Employer or business name.")
    annual_income: float = Field(..., ge=0, description="Declared annual income.")
    requested_amount: float = Field(..., gt=0, description="Requested loan principal.")
    tenure_months: int = Field(..., gt=0, le=480, description="Loan tenure in months.")
    purpose: Optional[str] = Field(default=None, description="Purpose of the loan.")
    application_date: Optional[date] = Field(default=None, description="Submission date.")
