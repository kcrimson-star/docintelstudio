"""M2: Document classifier node supporting Vision LLMs and deterministic keyword fallback."""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

from pydantic import BaseModel, Field

from app.llm.client import LLMClientManager
from app.schemas.registry import schema_registry


class ClassificationOutput(BaseModel):
    """Structured classification result returned by the M2 classifier."""

    doc_type: str = Field(..., description="Classified document type from the registered schema list.")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Classification confidence between 0 and 1.")
    rationale: str = Field(..., description="Brief explanation of why this document matches doc_type.")


_DEFAULT_KEYWORDS: Dict[str, List[str]] = {
    "invoice": [
        "tax invoice",
        "invoice",
        "invoice number",
        "invoice #",
        "inv-",
        "gstin",
        "cgst",
        "sgst",
        "igst",
        "due date",
        "bill to",
        "amount due",
        "subtotal",
    ],
    "purchase_order": [
        "purchase order",
        "p.o.",
        "po number",
        "po #",
        "po-",
        "expected delivery",
        "ship to",
        "ordered by",
        "order date",
    ],
    "contract": [
        "agreement",
        "master services agreement",
        "this contract",
        "hereinafter",
        "party a",
        "party b",
        "governing law",
        "termination",
        "indemnification",
        "confidentiality",
        "effective date",
        "clause",
    ],
    "kyc_form": [
        "know your customer",
        "kyc",
        "applicant name",
        "pan number",
        "aadhaar",
        "passport",
        "date of birth",
        "identity verification",
        "id document",
    ],
    "bank_statement": [
        "bank statement",
        "account statement",
        "opening balance",
        "closing balance",
        "ifsc",
        "account number",
        "debit",
        "credit",
        "statement period",
    ],
    "loan_application": [
        "loan application",
        "requested amount",
        "tenure",
        "annual income",
        "borrower",
        "application id",
        "employer name",
        "loan purpose",
    ],
}


def classify_document_heuristic(text: str, candidate_types: Optional[List[str]] = None) -> ClassificationOutput:
    """Deterministic keyword-scoring classifier across all registered schemas."""
    allowed = candidate_types or schema_registry.list_types()
    lower = (text or "").lower()

    scores: Dict[str, float] = {}
    matched_terms: Dict[str, List[str]] = {}

    for doc_type in allowed:
        keywords = list(_DEFAULT_KEYWORDS.get(doc_type, []))
        # Also include schema name words and field guide terms for dynamic schemas
        keywords.append(doc_type.replace("_", " "))
        try:
            cls = schema_registry.get(doc_type)
            for field_name in cls.model_fields:
                keywords.append(field_name.replace("_", " "))
        except KeyError:
            pass

        hits: List[str] = []
        raw_score = 0.0
        for idx, kw in enumerate(dict.fromkeys(keywords)):
            if re.search(r"\b" + re.escape(kw) + r"\b", lower):
                weight = 2.5 if idx < 3 else (1.5 if idx < len(_DEFAULT_KEYWORDS.get(doc_type, [])) else 0.6)
                raw_score += weight
                hits.append(kw)

        # Boost exact header phrases
        if doc_type == "purchase_order" and ("purchase order" in lower or "po number" in lower):
            raw_score += 3.5
        if doc_type == "invoice" and ("tax invoice" in lower or "invoice number" in lower or "invoice #" in lower):
            raw_score += 3.0
        if doc_type == "bank_statement" and ("opening balance" in lower or "bank statement" in lower):
            raw_score += 3.5
        if doc_type == "kyc_form" and ("kyc" in lower or "know your customer" in lower):
            raw_score += 3.5
        if doc_type == "contract" and ("governing law" in lower or "master services agreement" in lower):
            raw_score += 3.0

        scores[doc_type] = raw_score
        matched_terms[doc_type] = hits

    best_type = max(scores, key=lambda k: scores[k]) if scores else "invoice"
    total = sum(scores.values())
    best_score = scores.get(best_type, 0.0)

    if total <= 0:
        return ClassificationOutput(
            doc_type=best_type,
            confidence=0.35,
            rationale="No strong keyword markers found; defaulted to highest-priority schema.",
        )

    margin_ratio = best_score / total
    strength = min(1.0, best_score / 8.0)
    confidence = round(min(0.99, max(0.45, 0.45 * margin_ratio + 0.55 * strength)), 4)

    return ClassificationOutput(
        doc_type=best_type,
        confidence=confidence,
        rationale=f"Matched markers for {best_type}: {', '.join(matched_terms.get(best_type, [])[:6])}",
    )


def classify_document(
    text: str,
    images_b64: Optional[List[str]] = None,
    llm_manager: Optional[LLMClientManager] = None,
) -> ClassificationOutput:
    """Classify a parsed document into one of the registered schema document types."""
    manager = llm_manager or LLMClientManager()
    allowed_types = schema_registry.list_types()
    provider = manager.resolve_provider()

    if provider != "heuristic":
        try:
            descriptions = "\n".join(
                f"- {t}: {schema_registry.get(t).doc_type_description}" for t in allowed_types
            )
            system_prompt = (
                "You are an expert enterprise document classifier. "
                "Classify the provided document strictly into one of the registered document types."
            )
            user_prompt = (
                f"Registered document types:\n{descriptions}\n\n"
                f"Document content:\n{text[:4000]}\n\n"
                f"Return doc_type as one of {allowed_types} with confidence in [0.0, 1.0]."
            )
            result, _ = manager.create_structured(
                response_model=ClassificationOutput,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                images_b64=images_b64,
                max_retries=2,
                provider_override=provider,
            )
            if result.doc_type in allowed_types:
                return result
        except Exception:
            pass

    return classify_document_heuristic(text, candidate_types=allowed_types)
