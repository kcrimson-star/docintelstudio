"""Contract extraction schema including structured clauses for contract comparison."""

from __future__ import annotations

from datetime import date
from typing import ClassVar, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, model_validator

from app.schemas.base import BaseDocumentSchema, validate_date_order


class ContractClause(BaseModel):
    """Structured legal clause extracted from a contract."""

    clause_id: str = Field(..., min_length=1, description="Clause number or identifier (e.g., '3.1', 'Termination').")
    title: str = Field(..., min_length=1, description="Clause heading or topic.")
    category: str = Field(
        default="general",
        description="Normalized clause category (e.g., payment, termination, liability, confidentiality, ip, sla).",
    )
    summary: str = Field(..., min_length=1, description="Concise plain-language summary of the clause.")
    text: str = Field(..., min_length=1, description="Verbatim or normalized full text of the clause.")
    risk_level: Literal["low", "medium", "high"] = Field(default="low", description="Commercial/legal risk rating.")


class ContractSchema(BaseDocumentSchema):
    """Structured schema for legal agreements, MSAs, SOWs, and NDAs."""

    doc_type_name: ClassVar[str] = "contract"
    doc_type_description: ClassVar[str] = "Legal agreement or service contract containing parties, dates, and structured clauses."
    field_guide: ClassVar[Dict[str, str]] = {
        "contract_title": "Official agreement title (e.g., Master Services Agreement).",
        "party_a": "First contracting legal entity.",
        "party_b": "Second contracting legal entity.",
        "effective_date": "Start date when contract obligations take effect.",
        "expiration_date": "End date or renewal cutoff date (>= effective_date).",
        "governing_law": "Jurisdiction whose laws govern the contract.",
        "clauses": "Structured list of numbered or titled contract clauses for review and diffing.",
    }

    contract_title: str = Field(..., min_length=1, description="Contract title.")
    contract_number: Optional[str] = Field(default=None, description="Contract reference ID.")
    party_a: str = Field(..., min_length=1, description="First party legal name.")
    party_b: str = Field(..., min_length=1, description="Second party legal name.")
    effective_date: date = Field(..., description="Contract effective date.")
    expiration_date: Optional[date] = Field(default=None, description="Contract end/expiration date.")
    governing_law: Optional[str] = Field(default=None, description="Governing jurisdiction.")
    contract_value: Optional[float] = Field(default=None, ge=0, description="Total contract value if specified.")
    currency: str = Field(default="USD", description="3-letter currency code.")
    clauses: List[ContractClause] = Field(default_factory=list, description="Structured legal clauses.")

    @model_validator(mode="after")
    def validate_dates(self) -> "ContractSchema":
        validate_date_order(self.effective_date, self.expiration_date, "effective_date", "expiration_date")
        return self
