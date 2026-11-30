"""M3: Schema validation and business rule checks for self-correction."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

from pydantic import ValidationError

from app.schemas.registry import schema_registry


def validate_extracted_payload(doc_type: str, payload: Dict[str, Any]) -> Tuple[bool, List[str], Dict[str, Any]]:
    """
    Validate extracted dictionary against the registered Pydantic schema and business rules.
    Returns (is_valid, error_messages, normalized_payload).
    """
    try:
        schema_cls = schema_registry.get(doc_type)
    except KeyError as exc:
        return False, [str(exc)], payload

    try:
        validated = schema_cls.model_validate(payload)
        return True, [], validated.model_dump(mode="json")
    except ValidationError as exc:
        errors: List[str] = []
        for err in exc.errors():
            loc = ".".join(str(part) for part in err.get("loc", [])) or "__root__"
            msg = err.get("msg", "Validation error")
            errors.append(f"{loc}: {msg}")
        return False, errors, payload
    except Exception as exc:
        return False, [str(exc)], payload
