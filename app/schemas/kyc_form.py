"""KYC (Know Your Customer) form extraction schema."""

from __future__ import annotations

from datetime import date
from typing import ClassVar, Dict, Optional

from pydantic import Field, field_validator

from app.schemas.base import BaseDocumentSchema, PAN_PATTERN, validate_gstin_string


class KYCFormSchema(BaseDocumentSchema):
    """Structured schema for customer/vendor KYC onboarding forms."""

    doc_type_name: ClassVar[str] = "kyc_form"
    doc_type_description: ClassVar[str] = "Identity verification and Know Your Customer onboarding form."
    field_guide: ClassVar[Dict[str, str]] = {
        "applicant_name": "Full legal name of the individual or authorized signatory.",
        "pan_number": "10-character Indian PAN identifier matching ^[A-Z]{5}[0-9]{4}[A-Z]$.",
        "gstin": "Optional 15-character business GSTIN if entity KYC.",
        "id_document_type": "Type of government ID submitted (Passport, Aadhaar, Driving License, PAN Card).",
        "id_document_number": "Masked or full government ID number.",
    }

    applicant_name: str = Field(..., min_length=1, description="Applicant full legal name.")
    entity_name: Optional[str] = Field(default=None, description="Business/company name if corporate KYC.")
    date_of_birth: Optional[date] = Field(default=None, description="Date of birth (YYYY-MM-DD).")
    pan_number: Optional[str] = Field(default=None, description="10-character PAN number.")
    gstin: Optional[str] = Field(default=None, description="Optional 15-character GSTIN.")
    id_document_type: str = Field(..., min_length=1, description="Government ID document type.")
    id_document_number: str = Field(..., min_length=1, description="ID number.")
    address: Optional[str] = Field(default=None, description="Registered residential or business address.")
    email: Optional[str] = Field(default=None, description="Contact email address.")
    phone: Optional[str] = Field(default=None, description="Contact phone number.")

    @field_validator("pan_number", mode="before")
    @classmethod
    def check_pan(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        cleaned = v.strip().upper()
        if not cleaned:
            return None
        if not PAN_PATTERN.match(cleaned):
            raise ValueError(f"Invalid PAN format '{v}'. Expected 10-char PAN like ABCDE1234F.")
        return cleaned

    @field_validator("gstin", mode="before")
    @classmethod
    def check_gstin(cls, v: Optional[str]) -> Optional[str]:
        return validate_gstin_string(v)
