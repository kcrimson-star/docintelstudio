"""M3: Schema extractor with RAG prompt injection, Instructor structured output, and offline heuristic fallback."""

from __future__ import annotations

import json
import re
from datetime import date, datetime
from typing import Any, Callable, Dict, List, Optional, Tuple

from app.llm.client import LLMClientManager
from app.schemas.base import GSTIN_PATTERN, PAN_PATTERN
from app.schemas.registry import schema_registry

ExtractorHook = Callable[[str, str, List[Dict[str, Any]], Dict[str, Any], List[str], int], Dict[str, Any]]


def build_extraction_prompts(
    doc_type: str,
    raw_text: str,
    tables: List[Dict[str, Any]],
    rag_context: Dict[str, Any],
    validation_errors: Optional[List[str]] = None,
) -> Tuple[str, str]:
    """Assemble system and user prompts injecting M4 Field Definition Guide, examples, and retry errors."""
    schema_cls = schema_registry.get(doc_type)
    system_prompt = (
        f"You are an expert Document Intelligence extraction agent for '{doc_type}' documents.\n"
        f"Schema description: {schema_cls.doc_type_description}\n"
        "Extract every field strictly according to the Pydantic schema and validation rules. "
        "Format all dates as YYYY-MM-DD."
    )

    sections: List[str] = []

    field_defs = rag_context.get("field_definitions") or [
        {"field": k, "definition": v} for k, v in schema_cls.get_field_guide().items()
    ]
    if field_defs:
        guide_lines = [f"- {d['field']}: {d['definition']}" for d in field_defs]
        sections.append("### Field Definition Guide\n" + "\n".join(guide_lines))

    examples = rag_context.get("examples") or []
    if examples:
        ex_blocks = []
        for idx, ex in enumerate(examples[:3], start=1):
            ex_blocks.append(
                f"Example {idx} Context:\n{ex.get('context_snippet', '')}\n"
                f"Approved JSON:\n{json.dumps(ex.get('corrected_json', {}), indent=2)}"
            )
        sections.append("### Approved Few-Shot Examples\n" + "\n\n".join(ex_blocks))

    if tables:
        sections.append("### Extracted Tables\n" + json.dumps(tables[:5], indent=2, default=str))

    sections.append("### Document Text\n" + (raw_text or "")[:12000])

    if validation_errors:
        err_lines = "\n".join(f"- {e}" for e in validation_errors)
        sections.append(
            "### PREVIOUS VALIDATION ERRORS (FIX THESE)\n"
            f"Your previous extraction failed schema validation:\n{err_lines}\n"
            "Correct the values so all validation rules pass."
        )

    return system_prompt, "\n\n".join(sections)


# ---------------------------------------------------------------------------
# Deterministic Heuristic Extractors (used when no live LLM endpoint is active)
# ---------------------------------------------------------------------------

def _parse_number(val: str) -> float:
    cleaned = re.sub(r"[^0-9.\-]", "", val.replace(",", ""))
    return float(cleaned) if cleaned and cleaned not in {".", "-", "-."} else 0.0


def _parse_date_str(val: str) -> Optional[str]:
    val = val.strip()
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%m/%d/%Y", "%Y/%m/%d", "%d %b %Y", "%d %B %Y"):
        try:
            return datetime.strptime(val, fmt).date().isoformat()
        except ValueError:
            continue
    return None


_KNOWN_LABELS_STOP = (
    r"(?:"
    r"Invoice\s*(?:Number|No|#)|Vendor\s*Name|Vendor|Supplier|Buyer\s*Name|Buyer|Bill\s*To|"
    r"GSTIN|Invoice\s*Date|Issue\s*Date|Due\s*Date|Payment\s*Due|Subtotal|Sub\s*Total|"
    r"Tax\s*Amount|Total\s*Tax|Total\s*Amount|Grand\s*Total|Amount\s*Due|"
    r"PO\s*(?:Number|No|#)|Purchase\s*Order\s*Number|Order\s*Date|Expected\s*Delivery\s*Date|"
    r"Contract\s*(?:Title|Number|Value)|Agreement\s*Title|Party\s*[AB]|Effective\s*Date|"
    r"Expiration\s*Date|Governing\s*Law|Applicant\s*Name|Entity\s*Name|Date\s*of\s*Birth|"
    r"PAN\s*Number|ID\s*Document\s*(?:Type|Number)|Address|Email|Phone|"
    r"Bank\s*Name|Account\s*(?:Holder|Number)|IFSC\s*Code|Statement\s*Period\s*(?:Start|End)|"
    r"Opening\s*Balance|Closing\s*Balance|Application\s*ID|Employer\s*Name|Annual\s*Income|"
    r"Requested\s*Amount|Tenure\s*Months|Purpose|Application\s*Date"
    r")\s*[:\-]"
)


def _trim_at_next_label(raw: str) -> str:
    """Stop capturing if Docling merged multiple 'Label: Value' lines onto one paragraph."""
    m = re.search(rf"\s+(?={_KNOWN_LABELS_STOP})", raw, flags=re.IGNORECASE)
    if m:
        raw = raw[: m.start()]
    # Also stop before inline line-item rows like 'GPU Compute qty 2 x 500.00'
    m_item = re.search(r"\s+[A-Za-z0-9 &/\-]{2,40}\s+qty\s+\d+", raw, flags=re.IGNORECASE)
    if m_item:
        raw = raw[: m_item.start()]
    return raw.strip().strip("*")


def _find_labeled_value(text: str, labels: List[str]) -> Optional[str]:
    for label in labels:
        pattern = re.compile(rf"(?im)^\s*(?:\*\*)?{re.escape(label)}(?:\*\*)?\s*[:\-]\s*(.+?)\s*$")
        m = pattern.search(text)
        if m:
            return _trim_at_next_label(m.group(1))
        inline = re.compile(rf"(?i)\b{re.escape(label)}\s*[:\-]\s*([^\n|]+)")
        m2 = inline.search(text)
        if m2:
            return _trim_at_next_label(m2.group(1))
    return None


def _find_labeled_date(text: str, labels: List[str]) -> Optional[str]:
    raw = _find_labeled_value(text, labels)
    if raw:
        parsed = _parse_date_str(raw.split()[0] if re.match(r"^\d", raw) else raw)
        if parsed:
            return parsed
        m = re.search(r"(\d{4}-\d{2}-\d{2}|\d{2}[/-]\d{2}[/-]\d{4})", raw)
        if m:
            return _parse_date_str(m.group(1))
    return None


def _find_labeled_amount(text: str, labels: List[str]) -> Optional[float]:
    for label in labels:
        pattern = re.compile(
            rf"(?im)\b{re.escape(label)}\b[^0-9\n]{{0,15}}([$€£₹]|INR|USD|EUR)?\s*([0-9][0-9,]*(?:\.[0-9]+)?)"
        )
        m = pattern.search(text)
        if m:
            return _parse_number(m.group(2))
    return None


def _extract_markdown_table_rows(text: str) -> List[Dict[str, str]]:
    """Parse markdown pipe tables from Docling/DOCX output into list of row dicts."""
    lines = [ln.strip() for ln in text.splitlines()]
    rows_out: List[Dict[str, str]] = []
    i = 0
    while i < len(lines) - 1:
        if lines[i].startswith("|") and lines[i].endswith("|") and "---" in lines[i + 1]:
            headers = [h.strip().lower() for h in lines[i].strip("|").split("|")]
            j = i + 2
            while j < len(lines) and lines[j].startswith("|") and lines[j].endswith("|"):
                cells = [c.strip() for c in lines[j].strip("|").split("|")]
                row_dict = {
                    headers[k] if k < len(headers) and headers[k] else f"col_{k}": cells[k]
                    for k in range(len(cells))
                }
                if any(row_dict.values()):
                    rows_out.append(row_dict)
                j += 1
            if rows_out:
                return rows_out
            i = j
        else:
            i += 1
    return rows_out


def _extract_line_items(text: str, tables: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    raw_rows: List[Dict[str, Any]] = []
    for tbl in tables:
        if tbl.get("rows"):
            raw_rows.extend(tbl["rows"])
    if not raw_rows:
        raw_rows = _extract_markdown_table_rows(text)

    items: List[Dict[str, Any]] = []
    for row in raw_rows:
        norm = {str(k).strip().lower(): str(v).strip() for k, v in row.items()}
        desc = (
            norm.get("description")
            or norm.get("item")
            or norm.get("service")
            or norm.get("product")
            or norm.get("particulars")
        )
        if not desc or desc.lower() in {"total", "subtotal", "tax", "grand total"}:
            continue
        qty = _parse_number(norm.get("qty") or norm.get("quantity") or "1") or 1.0
        unit_price = _parse_number(
            norm.get("unit_price") or norm.get("unit price") or norm.get("rate") or norm.get("price") or "0"
        )
        tax_rate = _parse_number(norm.get("tax_rate") or norm.get("tax %") or norm.get("gst") or "0")
        amount = _parse_number(norm.get("amount") or norm.get("total") or norm.get("line total") or "0")
        if amount == 0.0 and qty > 0 and unit_price > 0:
            amount = round(qty * unit_price, 2)
        if unit_price == 0.0 and qty > 0 and amount > 0:
            unit_price = round(amount / qty, 2)
        items.append(
            {
                "description": desc,
                "quantity": qty,
                "unit_price": unit_price,
                "tax_rate": tax_rate,
                "amount": amount,
            }
        )

    if not items:
        # Fallback regex for plain-text lines like "1. Cloud Hosting | 2 x 500.00 = 1000.00" or "Item - Qty 2 @ 500 = 1000"
        line_pat = re.compile(
            r"(?im)^(?:\d+[\.\)]\s*|-\s*)?([A-Za-z][A-Za-z0-9 &/\-]{2,50}?)\s+"
            r"(?:qty[:\s]*)?(\d+(?:\.\d+)?)\s*(?:x|\*|@)\s*[$₹€]?\s*(\d[\d,]*(?:\.\d+)?)\s*(?:=|\s)\s*[$₹€]?\s*(\d[\d,]*(?:\.\d+)?)\s*$"
        )
        for m in line_pat.finditer(text):
            qty = _parse_number(m.group(2))
            unit_price = _parse_number(m.group(3))
            amount = _parse_number(m.group(4))
            items.append(
                {
                    "description": m.group(1).strip(),
                    "quantity": qty,
                    "unit_price": unit_price,
                    "tax_rate": 0.0,
                    "amount": amount,
                }
            )
    return items


def _detect_currency(text: str) -> str:
    if "USD" in text or "$" in text:
        return "USD"
    if "EUR" in text or "€" in text:
        return "EUR"
    if "GBP" in text or "£" in text:
        return "GBP"
    return "INR"


def _heuristic_extract(
    doc_type: str,
    raw_text: str,
    tables: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Deterministic field extractor covering built-in and dynamically registered schemas."""
    today_iso = date.today().isoformat()

    if doc_type == "invoice":
        gstin_match = re.search(r"\b([0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z])\b", raw_text.upper())
        inv_no = _find_labeled_value(raw_text, ["Invoice Number", "Invoice No", "Invoice #", "Inv No"]) or "INV-UNKNOWN"
        vendor = _find_labeled_value(raw_text, ["Vendor Name", "Vendor", "Supplier", "From", "Seller"]) or "Unknown Vendor"
        buyer = _find_labeled_value(raw_text, ["Buyer Name", "Buyer", "Bill To", "Customer", "Client"])
        inv_date = _find_labeled_date(raw_text, ["Invoice Date", "Issue Date", "Date"]) or today_iso
        due_date = _find_labeled_date(raw_text, ["Due Date", "Payment Due", "Pay By"])
        items = _extract_line_items(raw_text, tables)
        subtotal = _find_labeled_amount(raw_text, ["Subtotal", "Sub Total", "Taxable Value"])
        tax_amount = _find_labeled_amount(raw_text, ["Tax Amount", "Total Tax", "GST", "Tax"]) or 0.0
        total_amount = _find_labeled_amount(raw_text, ["Total Amount", "Grand Total", "Amount Due", "Total"])

        if items:
            items_sum = round(sum(i["amount"] for i in items), 2)
            if subtotal is None:
                subtotal = items_sum
            if total_amount is None:
                total_amount = round(items_sum + tax_amount, 2)
        elif total_amount is None:
            total_amount = round((subtotal or 0.0) + tax_amount, 2)

        return {
            "invoice_number": inv_no,
            "vendor_name": vendor,
            "buyer_name": buyer,
            "gstin": gstin_match.group(1) if gstin_match else None,
            "invoice_date": inv_date,
            "due_date": due_date,
            "currency": _detect_currency(raw_text),
            "line_items": items,
            "subtotal": subtotal,
            "tax_amount": tax_amount,
            "total_amount": total_amount,
        }

    if doc_type == "purchase_order":
        gstin_match = re.search(r"\b([0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z])\b", raw_text.upper())
        po_no = _find_labeled_value(raw_text, ["PO Number", "PO No", "Purchase Order Number", "PO #"]) or "PO-UNKNOWN"
        buyer = _find_labeled_value(raw_text, ["Buyer Name", "Buyer", "Ordered By", "Company"]) or "Unknown Buyer"
        vendor = _find_labeled_value(raw_text, ["Vendor Name", "Vendor", "Supplier"]) or "Unknown Vendor"
        order_date = _find_labeled_date(raw_text, ["Order Date", "PO Date", "Date"]) or today_iso
        deliv_date = _find_labeled_date(raw_text, ["Expected Delivery Date", "Delivery Date", "Expected Delivery"])
        items = _extract_line_items(raw_text, tables)
        tax_amount = _find_labeled_amount(raw_text, ["Tax Amount", "Tax", "GST"]) or 0.0
        total_amount = _find_labeled_amount(raw_text, ["Total Amount", "Grand Total", "Total"])
        if total_amount is None:
            total_amount = round(sum(i["amount"] for i in items) + tax_amount, 2)
        return {
            "po_number": po_no,
            "buyer_name": buyer,
            "vendor_name": vendor,
            "gstin": gstin_match.group(1) if gstin_match else None,
            "order_date": order_date,
            "expected_delivery_date": deliv_date,
            "currency": _detect_currency(raw_text),
            "line_items": items,
            "tax_amount": tax_amount,
            "total_amount": total_amount,
        }

    if doc_type == "contract":
        title = _find_labeled_value(raw_text, ["Contract Title", "Agreement Title", "Title"])
        if not title:
            first_lines = [ln.strip("#* ") for ln in raw_text.splitlines() if ln.strip()]
            title = first_lines[0][:120] if first_lines else "Service Agreement"
        contract_no = _find_labeled_value(raw_text, ["Contract Number", "Agreement ID", "Reference"])
        party_a = _find_labeled_value(raw_text, ["Party A", "Provider", "Vendor", "First Party"]) or "Party A"
        party_b = _find_labeled_value(raw_text, ["Party B", "Client", "Customer", "Second Party"]) or "Party B"
        eff_date = _find_labeled_date(raw_text, ["Effective Date", "Start Date", "Date"]) or today_iso
        exp_date = _find_labeled_date(raw_text, ["Expiration Date", "End Date", "Termination Date"])
        gov_law = _find_labeled_value(raw_text, ["Governing Law", "Jurisdiction"])
        val = _find_labeled_amount(raw_text, ["Contract Value", "Total Value", "Fee"])

        clauses: List[Dict[str, Any]] = []
        clause_pat = re.compile(
            r"(?im)^(?:#+\s*)?(?:Clause\s+)?(\d+(?:\.\d+)?)\s*[:\.\-]\s*([^\n]+)\n+(.+?)(?=\n(?:#+\s*)?(?:Clause\s+)?\d+(?:\.\d+)?\s*[:\.\-]|\Z)",
            re.DOTALL,
        )
        matches = list(clause_pat.finditer(raw_text))
        if not matches:
            # Handle Docling-merged single-paragraph numbered clauses (e.g., "1. Payment Terms Invoices are due... 2. Confidentiality ...")
            inline_pat = re.compile(
                r"(?:^|\s)(?:Clause\s+)?(\d+(?:\.\d+)?)\s*[:\.\-]\s*([A-Z][A-Za-z0-9 &/\-]{2,35}?)(?=\s+[A-Z][a-z])\s+(.+?)(?=(?:\s+(?:Clause\s+)?\d+(?:\.\d+)?\s*[:\.\-]\s*[A-Z])|\Z)",
                re.DOTALL,
            )
            matches = list(inline_pat.finditer(raw_text))

        for m in matches:
            cid = m.group(1).strip()
            ctitle = m.group(2).strip()
            ctext = re.sub(r"\s+", " ", m.group(3)).strip()
            lower_title = (ctitle + " " + ctext).lower()
            category = "general"
            for cat in ("payment", "termination", "liability", "confidentiality", "sla", "ip"):
                if cat in lower_title:
                    category = cat
                    break
            risk = "high" if any(w in lower_title for w in ("unlimited liability", "immediate termination", "penalty")) else (
                "medium" if any(w in lower_title for w in ("indemnif", "liability", "terminat")) else "low"
            )
            clauses.append(
                {
                    "clause_id": cid,
                    "title": ctitle,
                    "category": category,
                    "summary": ctext[:180],
                    "text": ctext,
                    "risk_level": risk,
                }
            )

        return {
            "contract_title": title,
            "contract_number": contract_no,
            "party_a": party_a,
            "party_b": party_b,
            "effective_date": eff_date,
            "expiration_date": exp_date,
            "governing_law": gov_law,
            "contract_value": val,
            "currency": _detect_currency(raw_text),
            "clauses": clauses,
        }

    if doc_type == "kyc_form":
        pan_m = re.search(r"\b([A-Z]{5}[0-9]{4}[A-Z])\b", raw_text.upper())
        gstin_m = re.search(r"\b([0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z])\b", raw_text.upper())
        email_m = re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", raw_text)
        phone_m = re.search(r"(?:\+?\d[\d\s\-]{7,14}\d)", raw_text)
        return {
            "applicant_name": _find_labeled_value(raw_text, ["Applicant Name", "Full Name", "Name"]) or "Unknown Applicant",
            "entity_name": _find_labeled_value(raw_text, ["Entity Name", "Company Name", "Business Name"]),
            "date_of_birth": _find_labeled_date(raw_text, ["Date of Birth", "DOB"]),
            "pan_number": pan_m.group(1) if pan_m and PAN_PATTERN.match(pan_m.group(1)) else None,
            "gstin": gstin_m.group(1) if gstin_m and GSTIN_PATTERN.match(gstin_m.group(1)) else None,
            "id_document_type": _find_labeled_value(raw_text, ["ID Document Type", "Document Type", "ID Type"]) or "PAN Card",
            "id_document_number": _find_labeled_value(raw_text, ["ID Document Number", "ID Number", "Document Number"])
            or (pan_m.group(1) if pan_m else "UNKNOWN"),
            "address": _find_labeled_value(raw_text, ["Address", "Registered Address"]),
            "email": email_m.group(0) if email_m else None,
            "phone": phone_m.group(0).strip() if phone_m else None,
        }

    if doc_type == "bank_statement":
        raw_rows = []
        for tbl in tables:
            raw_rows.extend(tbl.get("rows", []))
        if not raw_rows:
            raw_rows = _extract_markdown_table_rows(raw_text)
        txns: List[Dict[str, Any]] = []
        for row in raw_rows:
            norm = {str(k).strip().lower(): str(v).strip() for k, v in row.items()}
            d_str = norm.get("date") or norm.get("txn_date") or norm.get("txn date") or ""
            parsed_d = _parse_date_str(d_str)
            if not parsed_d:
                continue
            txns.append(
                {
                    "txn_date": parsed_d,
                    "description": norm.get("description") or norm.get("narration") or "Transaction",
                    "debit": _parse_number(norm.get("debit") or norm.get("withdrawal") or "0"),
                    "credit": _parse_number(norm.get("credit") or norm.get("deposit") or "0"),
                    "balance": _parse_number(norm.get("balance") or "0") if norm.get("balance") else None,
                }
            )
        opening = _find_labeled_amount(raw_text, ["Opening Balance"]) or 0.0
        closing = _find_labeled_amount(raw_text, ["Closing Balance"])
        if closing is None:
            closing = round(opening + sum(t["credit"] for t in txns) - sum(t["debit"] for t in txns), 2)
        start_d = _find_labeled_date(raw_text, ["Statement Period Start", "From Date", "Start Date"]) or today_iso
        end_d = _find_labeled_date(raw_text, ["Statement Period End", "To Date", "End Date"]) or start_d
        return {
            "bank_name": _find_labeled_value(raw_text, ["Bank Name", "Bank"]) or "Unknown Bank",
            "account_holder": _find_labeled_value(raw_text, ["Account Holder", "Account Name", "Customer Name"]) or "Unknown Holder",
            "account_number_masked": _find_labeled_value(raw_text, ["Account Number", "Account No"]) or "XXXX-0000",
            "ifsc_code": _find_labeled_value(raw_text, ["IFSC Code", "IFSC", "Routing"]),
            "statement_period_start": start_d,
            "statement_period_end": end_d,
            "currency": _detect_currency(raw_text),
            "opening_balance": opening,
            "closing_balance": closing,
            "transactions": txns,
        }

    if doc_type == "loan_application":
        return {
            "application_id": _find_labeled_value(raw_text, ["Application ID", "Loan ID", "Reference"]) or "LOAN-001",
            "applicant_name": _find_labeled_value(raw_text, ["Applicant Name", "Borrower Name", "Name"]) or "Unknown Borrower",
            "employer_name": _find_labeled_value(raw_text, ["Employer Name", "Employer", "Company"]),
            "annual_income": _find_labeled_amount(raw_text, ["Annual Income", "Income"]) or 0.0,
            "requested_amount": _find_labeled_amount(raw_text, ["Requested Amount", "Loan Amount", "Principal"]) or 1000.0,
            "tenure_months": int(_find_labeled_amount(raw_text, ["Tenure Months", "Tenure", "Duration"]) or 12),
            "purpose": _find_labeled_value(raw_text, ["Purpose", "Loan Purpose"]),
            "application_date": _find_labeled_date(raw_text, ["Application Date", "Date"]),
        }

    # Generic fallback for any dynamically added custom schema
    schema_cls = schema_registry.get(doc_type)
    generic: Dict[str, Any] = {}
    for fname, finfo in schema_cls.model_fields.items():
        label = fname.replace("_", " ")
        val = _find_labeled_value(raw_text, [label, fname])
        if val is not None:
            generic[fname] = val
    return generic


def extract_fields_for_document(
    doc_type: str,
    raw_text: str,
    tables: Optional[List[Dict[str, Any]]] = None,
    images_b64: Optional[List[str]] = None,
    rag_context: Optional[Dict[str, Any]] = None,
    validation_errors: Optional[List[str]] = None,
    retry_count: int = 0,
    llm_manager: Optional[LLMClientManager] = None,
    custom_hook: Optional[ExtractorHook] = None,
) -> Tuple[Dict[str, Any], Any]:
    """
    Extract structured fields for doc_type using Instructor + Vision LLM (or deterministic fallback).
    Returns (extracted_dict, raw_completion).
    """
    tables = tables or []
    rag_context = rag_context or {}
    validation_errors = validation_errors or []

    if custom_hook is not None:
        return custom_hook(doc_type, raw_text, tables, rag_context, validation_errors, retry_count), None

    manager = llm_manager or LLMClientManager()
    provider = manager.resolve_provider()

    if provider != "heuristic":
        schema_cls = schema_registry.get(doc_type)
        sys_prompt, user_prompt = build_extraction_prompts(
            doc_type=doc_type,
            raw_text=raw_text,
            tables=tables,
            rag_context=rag_context,
            validation_errors=validation_errors,
        )
        try:
            parsed_model, completion = manager.create_structured(
                response_model=schema_cls,
                system_prompt=sys_prompt,
                user_prompt=user_prompt,
                images_b64=images_b64,
                provider_override=provider,
            )
            return parsed_model.model_dump(mode="json"), completion
        except Exception as exc:
            # If LLM call failed validation after Instructor retries, surface error for LangGraph retry or fallback
            if retry_count == 0:
                pass
            raise RuntimeError(f"LLM extraction failed for {doc_type}: {exc}") from exc

    return _heuristic_extract(doc_type=doc_type, raw_text=raw_text, tables=tables), None
