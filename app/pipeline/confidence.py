"""M3: Per-field confidence estimation combining logprobs (when available) and document grounding."""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional

from app.config import settings
from app.schemas.base import GSTIN_PATTERN, PAN_PATTERN


def _extract_token_logprobs(completion: Any) -> Dict[str, float]:
    """Extract token -> probability map from OpenAI-style logprobs if returned by the LLM."""
    token_probs: Dict[str, float] = {}
    if completion is None:
        return token_probs

    try:
        choices = getattr(completion, "choices", None) or []
        if not choices:
            return token_probs
        logprobs_obj = getattr(choices[0], "logprobs", None)
        content_items = getattr(logprobs_obj, "content", None) or []
        for item in content_items:
            tok = getattr(item, "token", "") or ""
            lp = getattr(item, "logprob", None)
            if tok and lp is not None:
                token_probs[tok.strip().lower()] = min(1.0, max(0.0, math.exp(float(lp))))
    except Exception:
        pass
    return token_probs


def _value_grounding_score(field_name: str, value: Any, raw_text: str, tables: List[Dict[str, Any]]) -> float:
    """Estimate grounding confidence in [0.0, 1.0] for a field value against parsed document text."""
    if value is None or value == "" or value == []:
        return 0.35

    haystack = (raw_text or "").lower()
    if tables:
        haystack += " " + str(tables).lower()

    if isinstance(value, list):
        if not value:
            return 0.4
        # Average grounding across list items' stringified values
        item_scores: List[float] = []
        for entry in value[:20]:
            if isinstance(entry, dict):
                sub = [
                    _value_grounding_score(k, v, raw_text, tables)
                    for k, v in entry.items()
                    if v is not None
                ]
                item_scores.append(sum(sub) / len(sub) if sub else 0.7)
            else:
                item_scores.append(_value_grounding_score(field_name, entry, raw_text, tables))
        return round(sum(item_scores) / len(item_scores), 4)

    val_str = str(value).strip()
    val_lower = val_str.lower()

    # Exact format bonus for strict identifiers
    if field_name == "gstin":
        base = 0.96 if GSTIN_PATTERN.match(val_str.upper()) else 0.3
        return base if val_lower in haystack else round(base * 0.85, 4)
    if field_name == "pan_number":
        base = 0.96 if PAN_PATTERN.match(val_str.upper()) else 0.3
        return base if val_lower in haystack else round(base * 0.85, 4)

    if val_lower in haystack:
        return 0.95

    # Numeric formatting check (e.g. 1180.0 vs 1,180.00)
    if isinstance(value, (int, float)):
        num_variants = {
            f"{value:.2f}",
            f"{value:,.2f}",
            f"{value:g}",
            str(int(value)) if float(value).is_integer() else str(value),
        }
        if any(v.lower() in haystack for v in num_variants):
            return 0.93
        return 0.78

    # Date variants (2026-03-15 vs 15/03/2026 vs 15-03-2026)
    if re.match(r"^\d{4}-\d{2}-\d{2}$", val_str):
        y, m, d = val_str.split("-")
        date_variants = [val_str, f"{d}/{m}/{y}", f"{d}-{m}-{y}", f"{m}/{d}/{y}"]
        if any(dv in haystack for dv in date_variants):
            return 0.94
        return 0.76

    # Partial token overlap for names/addresses/descriptions
    tokens = [t for t in re.findall(r"[a-z0-9]+", val_lower) if len(t) > 1]
    if tokens:
        matched = sum(1 for t in tokens if t in haystack)
        ratio = matched / len(tokens)
        return round(0.55 + 0.38 * ratio, 4)

    return 0.65


def compute_field_confidences(
    extracted_data: Dict[str, Any],
    raw_text: str,
    tables: Optional[List[Dict[str, Any]]] = None,
    validation_errors: Optional[List[str]] = None,
    completion: Any = None,
) -> Dict[str, float]:
    """
    Compute per-field confidence scores in [0.0, 1.0].
    Combines LLM token logprobs (when returned), text/table grounding, and validation penalties.
    """
    tables = tables or []
    errors = validation_errors or []
    token_probs = _extract_token_logprobs(completion)
    confidences: Dict[str, float] = {}

    for field_name, value in extracted_data.items():
        grounding = _value_grounding_score(field_name, value, raw_text, tables)

        if token_probs and value is not None:
            val_tokens = re.findall(r"[a-z0-9]+", str(value).lower())
            probs = [token_probs[t] for t in val_tokens if t in token_probs]
            if probs:
                lp_score = sum(probs) / len(probs)
                score = 0.55 * lp_score + 0.45 * grounding
            else:
                score = grounding
        else:
            score = grounding

        # Penalize fields explicitly named in validation errors
        if any(err.startswith(f"{field_name}:") or f" {field_name} " in err for err in errors):
            score = min(score, 0.45)

        confidences[field_name] = round(min(0.99, max(0.05, score)), 4)

    return confidences


def get_low_confidence_fields(field_confidences: Dict[str, float], threshold: Optional[float] = None) -> List[str]:
    """Return field names whose confidence falls below the review threshold."""
    cutoff = threshold if threshold is not None else settings.doc_intel_low_confidence_threshold
    return [k for k, v in field_confidences.items() if v < cutoff]
