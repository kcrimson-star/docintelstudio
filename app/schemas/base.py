"""Base document schema utilities and shared validation rules."""

from __future__ import annotations

import re
from datetime import date
from typing import Any, ClassVar, Dict, Optional

from pydantic import BaseModel, ConfigDict

# Standard 15-character Indian GSTIN format:
# 2-digit state code + 10-char PAN + 1 entity code + 'Z' + 1 checksum alphanumeric
GSTIN_PATTERN = re.compile(r"^[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z]{1}[1-9A-Z]{1}Z[0-9A-Z]{1}$")
PAN_PATTERN = re.compile(r"^[A-Z]{5}[0-9]{4}[A-Z]{1}$")


def validate_gstin_string(value: Optional[str]) -> Optional[str]:
    """Validate optional GSTIN string against the standard 15-character GSTIN regex."""
    if value is None:
        return None
    cleaned = value.strip().upper()
    if not cleaned:
        return None
    if not GSTIN_PATTERN.match(cleaned):
        raise ValueError(
            f"Invalid GSTIN format '{value}'. Expected 15-char GSTIN matching {GSTIN_PATTERN.pattern}."
        )
    return cleaned


def validate_date_order(start: Optional[date], end: Optional[date], start_name: str, end_name: str) -> None:
    """Ensure end date is on or after start date when both are present."""
    if start is not None and end is not None and end < start:
        raise ValueError(f"{end_name} ({end.isoformat()}) must be >= {start_name} ({start.isoformat()}).")


class BaseDocumentSchema(BaseModel):
    """Base Pydantic class inherited by all document extraction schemas."""

    model_config = ConfigDict(extra="ignore", populate_by_name=True, str_strip_whitespace=True)

    doc_type_name: ClassVar[str] = "unknown"
    doc_type_description: ClassVar[str] = "Generic document"
    field_guide: ClassVar[Dict[str, str]] = {}

    @classmethod
    def get_field_guide(cls) -> Dict[str, str]:
        """Return field definitions combining explicit field_guide and Pydantic Field descriptions."""
        guide: Dict[str, str] = {}
        for name, field_info in cls.model_fields.items():
            desc = cls.field_guide.get(name) or field_info.description or f"Field {name}"
            guide[name] = desc
        for extra_k, extra_v in cls.field_guide.items():
            guide.setdefault(extra_k, extra_v)
        return guide

    @classmethod
    def schema_summary(cls) -> Dict[str, Any]:
        """Return JSON-serializable metadata describing this schema."""
        return {
            "doc_type": cls.doc_type_name,
            "description": cls.doc_type_description,
            "fields": {
                name: {
                    "type": str(info.annotation),
                    "required": info.is_required(),
                    "description": cls.field_guide.get(name) or info.description or "",
                }
                for name, info in cls.model_fields.items()
            },
            "json_schema": cls.model_json_schema(),
        }
