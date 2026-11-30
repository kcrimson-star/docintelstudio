"""Export (JSON/CSV/Excel), Contract Diff, and ERP/Google Sheets integration stub."""

from __future__ import annotations

import difflib
import io
import json
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd


def export_document_bytes(doc_record: Dict[str, Any], fmt: str) -> Tuple[bytes, str, str]:
    """
    Serialize an extracted/approved document record into JSON, CSV, or Excel (.xlsx).
    Returns (payload_bytes, media_type, filename).
    """
    fmt_lower = fmt.lower().strip()
    data = doc_record.get("corrected_data") or doc_record.get("extracted_data") or {}
    base_name = (doc_record.get("filename") or doc_record.get("id") or "document").rsplit(".", 1)[0]

    if fmt_lower == "json":
        payload = {
            "id": doc_record.get("id"),
            "filename": doc_record.get("filename"),
            "doc_type": doc_record.get("doc_type"),
            "doc_type_confidence": doc_record.get("doc_type_confidence"),
            "status": doc_record.get("status"),
            "processing_time_seconds": doc_record.get("processing_time_seconds"),
            "time_per_page_seconds": doc_record.get("time_per_page_seconds"),
            "data": data,
            "field_confidences": doc_record.get("field_confidences", {}),
            "validation_errors": doc_record.get("validation_errors", []),
        }
        return (
            json.dumps(payload, indent=2, default=str).encode("utf-8"),
            "application/json",
            f"{base_name}.json",
        )

    # Flatten nested list items for tabular exports
    scalar_fields = {k: v for k, v in data.items() if not isinstance(v, list)}
    list_key = next((k for k, v in data.items() if isinstance(v, list) and v), None)

    if fmt_lower == "csv":
        if list_key:
            rows = [{**scalar_fields, **item} if isinstance(item, dict) else {**scalar_fields, list_key: item} for item in data[list_key]]
        else:
            rows = [scalar_fields or {"status": doc_record.get("status")}]
        df = pd.DataFrame(rows)
        return df.to_csv(index=False).encode("utf-8"), "text/csv", f"{base_name}.csv"

    if fmt_lower in {"xlsx", "excel"}:
        buf = io.BytesIO()
        summary_rows = [
            {"field": k, "value": json.dumps(v) if isinstance(v, (dict, list)) else v, "confidence": doc_record.get("field_confidences", {}).get(k)}
            for k, v in data.items()
        ]
        with pd.ExcelWriter(buf, engine="openpyxl") as writer:
            pd.DataFrame(summary_rows or [{"field": "status", "value": doc_record.get("status")}]).to_excel(
                writer, sheet_name="Summary", index=False
            )
            if list_key and isinstance(data[list_key][0], dict):
                pd.DataFrame(data[list_key]).to_excel(
                    writer, sheet_name=list_key[:31].title(), index=False
                )
        return (
            buf.getvalue(),
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            f"{base_name}.xlsx",
        )

    raise ValueError(f"Unsupported export format '{fmt}'. Expected json, csv, or xlsx.")


def compare_contract_clauses(
    contract_a: Dict[str, Any],
    contract_b: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Compare two ContractSchema payloads and return added, removed, modified, and unchanged clauses.
    """
    clauses_a: List[Dict[str, Any]] = contract_a.get("clauses") or []
    clauses_b: List[Dict[str, Any]] = contract_b.get("clauses") or []

    def _key(c: Dict[str, Any]) -> str:
        cid = str(c.get("clause_id") or "").strip().lower()
        title = str(c.get("title") or "").strip().lower()
        return cid or title

    map_a = {_key(c): c for c in clauses_a}
    map_b = {_key(c): c for c in clauses_b}

    added: List[Dict[str, Any]] = []
    removed: List[Dict[str, Any]] = []
    modified: List[Dict[str, Any]] = []
    unchanged: List[Dict[str, Any]] = []

    for k, ca in map_a.items():
        if k not in map_b:
            removed.append({"clause_id": ca.get("clause_id"), "title": ca.get("title"), "old_text": ca.get("text")})
            continue
        cb = map_b[k]
        text_a = (ca.get("text") or "").strip()
        text_b = (cb.get("text") or "").strip()
        if text_a == text_b and ca.get("risk_level") == cb.get("risk_level"):
            unchanged.append({"clause_id": ca.get("clause_id"), "title": ca.get("title")})
        else:
            diff_lines = list(
                difflib.unified_diff(
                    text_a.splitlines(),
                    text_b.splitlines(),
                    fromfile="contract_a",
                    tofile="contract_b",
                    lineterm="",
                )
            )
            modified.append(
                {
                    "clause_id": cb.get("clause_id") or ca.get("clause_id"),
                    "title": cb.get("title") or ca.get("title"),
                    "old_text": text_a,
                    "new_text": text_b,
                    "old_risk_level": ca.get("risk_level"),
                    "new_risk_level": cb.get("risk_level"),
                    "diff": "\n".join(diff_lines),
                }
            )

    for k, cb in map_b.items():
        if k not in map_a:
            added.append({"clause_id": cb.get("clause_id"), "title": cb.get("title"), "new_text": cb.get("text")})

    changed_clauses = [
        {"change_type": "added", **c} for c in added
    ] + [
        {"change_type": "removed", **c} for c in removed
    ] + [
        {"change_type": "modified", **c} for c in modified
    ]

    return {
        "contract_a_title": contract_a.get("contract_title"),
        "contract_b_title": contract_b.get("contract_title"),
        "total_changed": len(changed_clauses),
        "changed_clauses": changed_clauses,
        "added": added,
        "removed": removed,
        "modified": modified,
        "unchanged_count": len(unchanged),
    }


def push_invoice_to_erp_stub(
    doc_record: Dict[str, Any],
    target_system: str = "google_sheets",
    webhook_url: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Integration stub pushing extracted/approved invoice data to Google Sheets or a mock ERP endpoint.
    """
    data = doc_record.get("corrected_data") or doc_record.get("extracted_data") or {}
    erp_payload = {
        "external_doc_id": doc_record.get("id"),
        "doc_type": doc_record.get("doc_type"),
        "invoice_number": data.get("invoice_number"),
        "vendor_name": data.get("vendor_name"),
        "gstin": data.get("gstin"),
        "invoice_date": data.get("invoice_date"),
        "due_date": data.get("due_date"),
        "currency": data.get("currency", "INR"),
        "tax_amount": data.get("tax_amount", 0.0),
        "total_amount": data.get("total_amount", 0.0),
        "line_item_count": len(data.get("line_items") or []),
    }
    return {
        "integration_id": f"sync-{uuid.uuid4().hex[:10]}",
        "target_system": target_system,
        "webhook_url": webhook_url or f"mock://{target_system}/v1/invoices",
        "status": "queued_mock_sync",
        "synced_at": datetime.now(timezone.utc).isoformat(),
        "payload": erp_payload,
    }
