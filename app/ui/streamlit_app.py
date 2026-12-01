"""M6: Streamlit Human-in-the-Loop Review, Upload, Batch, Contract Diff & Export UI."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict

import httpx
import streamlit as st

# Ensure repo root is importable when launched via `streamlit run app/ui/streamlit_app.py`
ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.config import settings
from app.pipeline.validator import validate_extracted_payload
from app.rag.vector_store import VectorExampleStore
from app.schemas.registry import schema_registry
from app.services.extras import compare_contract_clauses, export_document_bytes, push_invoice_to_erp_stub
from app.storage.database import DocumentRepository

API_URL = os.getenv("DOC_INTEL_API_URL", settings.doc_intel_api_url).rstrip("/")

st.set_page_config(page_title="DocIntel Agent — Review Console", layout="wide")


def _api_available() -> bool:
    try:
        r = httpx.get(f"{API_URL}/health", timeout=0.8)
        return r.status_code == 200
    except Exception:
        return False


def _confidence_badge(score: float) -> str:
    if score >= 0.85:
        return f":green[HIGH ({score:.0%})]"
    if score >= settings.doc_intel_low_confidence_threshold:
        return f":orange[MEDIUM ({score:.0%})]"
    return f":red[LOW ({score:.0%})]"


@st.cache_resource
def _get_local_services():
    repo = DocumentRepository()
    rag = VectorExampleStore(db_path=repo.db_path)
    return repo, rag


def _inject_polish_css() -> None:
    st.markdown(
        """
        <style>
        .stApp { transition: background 0.3s cubic-bezier(0.22, 1, 0.36, 1); }
        div[data-testid="stMetric"], div.stExpander {
            border-radius: 14px;
            transition: transform 280ms cubic-bezier(0.22, 1, 0.36, 1), box-shadow 280ms ease;
        }
        div[data-testid="stMetric"]:hover { transform: translateY(-2px); }
        button[kind="primary"] {
            border-radius: 10px !important;
            transition: transform 180ms cubic-bezier(0.34, 1.45, 0.64, 1) !important;
        }
        button[kind="primary"]:active { transform: scale(0.96) !important; }
        .tour-card {
            padding: 16px 20px;
            border-radius: 16px;
            border: 1px solid rgba(59,130,246,0.35);
            background: rgba(59,130,246,0.08);
            backdrop-filter: blur(12px);
            margin-bottom: 14px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_tutorial_bubble() -> None:
    if "st_tour_done" not in st.session_state:
        st.session_state.st_tour_done = False
    if "st_tour_step" not in st.session_state:
        st.session_state.st_tour_step = 0

    if st.session_state.st_tour_done:
        return

    steps = [
        ("1/4 · Upload Documents", "Go to 'Upload & Batch' to ingest PDFs, scanned images, or DOCX files."),
        ("2/4 · Review Confidence", "Inspect color-coded per-field confidence bars and validation rules in 'Review Queue'."),
        ("3/4 · Approve & Learn", "Fix any field and click 'Approve & Save to Example Store' to teach the M4 RAG index."),
        ("4/4 · Compare & Export", "Export JSON/CSV/Excel, diff contracts, or use the Studio Web UI at http://localhost:8000."),
    ]
    idx = st.session_state.st_tour_step
    title, body = steps[idx]
    st.markdown(f'<div class="tour-card"><strong>Tutorial ({title})</strong><br/>{body}</div>', unsafe_allow_html=True)
    c1, c2, _ = st.columns([1, 1, 6])
    if c1.button("Next" if idx < len(steps) - 1 else "Finish Tour", key="st_tour_next"):
        if idx < len(steps) - 1:
            st.session_state.st_tour_step += 1
        else:
            st.session_state.st_tour_done = True
        st.rerun()
    if c2.button("Skip Tutorial", key="st_tour_skip"):
        st.session_state.st_tour_done = True
        st.rerun()


def main() -> None:
    _inject_polish_css()
    st.title("Document Intelligence & Extraction Agent")
    st.caption("Docling OCR + Instructor/Pydantic + LangGraph Self-Correction + sqlite-vec RAG + HITL Review")
    _render_tutorial_bubble()

    use_api = _api_available()
    repo, rag = _get_local_services()

    with st.sidebar:
        st.subheader("System Status")
        st.write(f"Backend mode: **{'FastAPI (' + API_URL + ')' if use_api else 'Direct Local DB'}**")
        from app.llm.client import LLMClientManager
        _llm = LLMClientManager()
        _provider = _llm.resolve_provider()
        _provider_label = "LangGraph · Local Fallback" if _provider == "heuristic" else f"LangGraph · {_provider.capitalize()}"
        st.write(f"Agent engine: **{_provider_label}**")
        st.write(f"Active model: `{_llm.active_model()}`")
        st.write("Registered Schemas:")
        for t in schema_registry.list_types():
            st.markdown(f"- `{t}`")
        examples_count = len(repo.list_correction_examples())
        st.metric("Learned Human Examples (M4)", examples_count)
        if st.button("Replay Tutorial"):
            st.session_state.st_tour_done = False
            st.session_state.st_tour_step = 0
            st.rerun()

    tab_review, tab_upload, tab_diff, tab_schemas, tab_faq = st.tabs(
        ["Review Queue", "Upload & Batch", "Contract Diff", "Schema Registry", "FAQ"]
    )

    with tab_upload:
        st.subheader("Upload Document (PDF, JPG/PNG, DOCX)")
        col_u1, col_u2 = st.columns([2, 1])
        with col_u1:
            uploaded = st.file_uploader("Choose a document", type=["pdf", "png", "jpg", "jpeg", "docx"])
        with col_u2:
            doc_type_hint = st.selectbox("Document Type Hint", ["auto"] + schema_registry.list_types())

        if uploaded is not None and st.button("Process Document", type="primary"):
            with st.spinner("Parsing with Docling & running LangGraph extraction..."):
                if use_api:
                    resp = httpx.post(
                        f"{API_URL}/upload",
                        files={"file": (uploaded.name, uploaded.getvalue(), uploaded.type or "application/octet-stream")},
                        data={"doc_type": doc_type_hint},
                        timeout=120.0,
                    )
                    if resp.status_code >= 400:
                        st.error(f"Processing failed ({resp.status_code}): {resp.text}")
                    else:
                        st.success(f"Processed `{uploaded.name}` as `{resp.json()['doc_type']}`!")
                        st.rerun()
                else:
                    from app.pipeline.graph import DocumentIntelligencePipeline
                    import uuid

                    settings.ensure_directories()
                    doc_id = str(uuid.uuid4())
                    dest = settings.doc_intel_upload_dir / f"{doc_id}_{uploaded.name}"
                    dest.write_bytes(uploaded.getvalue())
                    pipeline = DocumentIntelligencePipeline(vector_store=rag)
                    try:
                        state = pipeline.run_on_file(str(dest), document_id=doc_id, doc_type_hint=doc_type_hint)
                        repo.create_or_update_document(
                            {
                                "id": doc_id,
                                "filename": uploaded.name,
                                "file_path": str(dest),
                                "file_type": state.get("file_type", dest.suffix.lstrip(".")),
                                "page_count": state.get("page_count", 1),
                                "parser_backend": state.get("parser_backend", "docling"),
                                "doc_type": state.get("doc_type", "unknown"),
                                "doc_type_confidence": state.get("doc_type_confidence", 0.0),
                                "status": state.get("status", "pending_review"),
                                "raw_text": state.get("raw_text", ""),
                                "tables": state.get("tables", []),
                                "extracted_data": state.get("extracted_data", {}),
                                "field_confidences": state.get("field_confidences", {}),
                                "validation_errors": state.get("validation_errors", []),
                                "retry_count": state.get("retry_count", 0),
                                "processing_time_seconds": state.get("processing_time_seconds", 0.0),
                                "time_per_page_seconds": state.get("time_per_page_seconds", 0.0),
                            }
                        )
                        st.success(f"Processed `{uploaded.name}` as `{state['doc_type']}`!")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Processing error: {exc}")

        st.divider()
        st.subheader("Batch Process Folder")
        batch_dir = st.text_input("Folder path on server", value="tests/golden/samples")
        if st.button("Run Batch Processing"):
            if use_api:
                r = httpx.post(f"{API_URL}/batch", json={"directory": batch_dir}, timeout=300.0)
                if r.status_code >= 400:
                    st.error(r.text)
                else:
                    st.json(r.json())
            else:
                st.info("Start FastAPI (`uvicorn app.api.main:app`) to trigger `/batch` over HTTP.")

    with tab_review:
        docs = (
            httpx.get(f"{API_URL}/documents", timeout=10.0).json()["documents"]
            if use_api
            else repo.list_documents()
        )
        if not docs:
            st.info("No processed documents yet. Upload a document in the 'Upload & Batch' tab.")
        else:
            options = {
                f"{d['filename']} | {d['doc_type']} | {d['status']} ({d['id'][:8]})": d
                for d in docs
            }
            selected_label = st.selectbox("Select Document", list(options.keys()))
            doc = options[selected_label]

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Document Type", doc["doc_type"], f"{doc['doc_type_confidence']:.0%} conf")
            m2.metric("Status", doc["status"])
            m3.metric("Retries", doc["retry_count"])
            m4.metric("Time / Page", f"{doc['time_per_page_seconds']:.3f}s", f"{doc['page_count']} pages")

            if doc.get("validation_errors"):
                st.warning("Validation Warnings:\n" + "\n".join(f"- {e}" for e in doc["validation_errors"]))

            left_col, right_col = st.columns([1, 1.3])
            with left_col:
                st.subheader("Parsed Document Context")
                st.text_area("Extracted Markdown / OCR Text", value=doc.get("raw_text", ""), height=420, disabled=True)
                if doc.get("tables"):
                    with st.expander(f"Extracted Tables ({len(doc['tables'])})"):
                        st.json(doc["tables"])

            with right_col:
                st.subheader("Extracted Fields & Confidence Scores")
                current_data: Dict[str, Any] = dict(doc.get("corrected_data") or doc.get("extracted_data") or {})
                confs: Dict[str, float] = doc.get("field_confidences") or {}
                edited_data: Dict[str, Any] = {}

                with st.form(key=f"review_form_{doc['id']}"):
                    edited_type = st.selectbox(
                        "Document Type",
                        schema_registry.list_types(),
                        index=schema_registry.list_types().index(doc["doc_type"])
                        if doc["doc_type"] in schema_registry.list_types()
                        else 0,
                    )

                    for field_name, val in current_data.items():
                        score = float(confs.get(field_name, 0.8))
                        c_label, c_bar = st.columns([2, 1])
                        c_label.markdown(f"**`{field_name}`** — {_confidence_badge(score)}")
                        c_bar.progress(min(1.0, max(0.0, score)))

                        if isinstance(val, (list, dict)):
                            raw_json = st.text_area(
                                f"Edit {field_name} (JSON)",
                                value=json.dumps(val, indent=2, default=str),
                                height=140,
                                key=f"{doc['id']}_{field_name}",
                            )
                            try:
                                edited_data[field_name] = json.loads(raw_json)
                            except json.JSONDecodeError:
                                edited_data[field_name] = val
                        elif isinstance(val, (int, float)) and not isinstance(val, bool):
                            edited_data[field_name] = st.number_input(
                                field_name,
                                value=float(val),
                                key=f"{doc['id']}_{field_name}",
                                label_visibility="collapsed",
                            )
                        else:
                            edited_data[field_name] = st.text_input(
                                field_name,
                                value="" if val is None else str(val),
                                key=f"{doc['id']}_{field_name}",
                                label_visibility="collapsed",
                            )
                            if edited_data[field_name] == "" and val is None:
                                edited_data[field_name] = None

                    approve_clicked = st.form_submit_button("Approve & Save to Example Store", type="primary")

                if approve_clicked:
                    is_valid, errs, normalized = validate_extracted_payload(edited_type, edited_data)
                    if not is_valid:
                        st.error("Validation failed:\n" + "\n".join(f"- {e}" for e in errs))
                    else:
                        if use_api:
                            resp = httpx.post(
                                f"{API_URL}/documents/{doc['id']}/approve",
                                json={"corrected_data": normalized, "doc_type": edited_type},
                                timeout=30.0,
                            )
                            if resp.status_code >= 400:
                                st.error(resp.text)
                            else:
                                st.success("Approved and saved to M4 RAG Example Store!")
                                st.rerun()
                        else:
                            repo.approve_document(doc["id"], corrected_data=normalized, doc_type=edited_type)
                            rag.add_corrected_example(
                                doc_type=edited_type,
                                raw_document_context=doc.get("raw_text", ""),
                                corrected_json=normalized,
                                example_id=f"example::{edited_type}::{doc['id']}",
                            )
                            st.success("Approved and saved to M4 RAG Example Store!")
                            st.rerun()

                st.divider()
                st.subheader("Export & Integrations")
                exp1, exp2, exp3, exp4 = st.columns(4)
                for col, fmt_name, label in [
                    (exp1, "json", "Download JSON"),
                    (exp2, "csv", "Download CSV"),
                    (exp3, "xlsx", "Download Excel"),
                ]:
                    bdata, mime, fname = export_document_bytes(doc, fmt_name)
                    col.download_button(label=label, data=bdata, file_name=fname, mime=mime)

                if exp4.button("Push to ERP / Sheet"):
                    res = push_invoice_to_erp_stub(doc)
                    st.json(res)

    with tab_diff:
        st.subheader("Contract Clause Comparison (/compare_contracts)")
        ca, cb = st.columns(2)
        file_a = ca.file_uploader("Contract Version A", type=["pdf", "docx"], key="diff_a")
        file_b = cb.file_uploader("Contract Version B", type=["pdf", "docx"], key="diff_b")
        if file_a and file_b and st.button("Compare Contracts", type="primary"):
            if use_api:
                r = httpx.post(
                    f"{API_URL}/compare_contracts",
                    files={
                        "file_a": (file_a.name, file_a.getvalue(), "application/octet-stream"),
                        "file_b": (file_b.name, file_b.getvalue(), "application/octet-stream"),
                    },
                    timeout=120.0,
                )
                st.json(r.json())
            else:
                from app.pipeline.graph import DocumentIntelligencePipeline
                import tempfile

                pipeline = DocumentIntelligencePipeline(vector_store=rag)
                with tempfile.TemporaryDirectory() as td:
                    pa = Path(td) / file_a.name
                    pb = Path(td) / file_b.name
                    pa.write_bytes(file_a.getvalue())
                    pb.write_bytes(file_b.getvalue())
                    sa = pipeline.run_on_file(str(pa), doc_type_hint="contract")
                    sb = pipeline.run_on_file(str(pb), doc_type_hint="contract")
                    st.json(compare_contract_clauses(sa["extracted_data"], sb["extracted_data"]))

    with tab_schemas:
        st.subheader("Dynamic Schema Registry")
        st.write("Register new schemas in `app/config.py` under `schema_registry_modules`.")
        for meta in schema_registry.list_metadata():
            with st.expander(f"{meta['doc_type']} — {meta['description']}"):
                st.json(meta["fields"])

    with tab_faq:
        st.subheader("Frequently Asked Questions")
        faqs = [
            ("Do I really need a Vision LLM like Qwen-VL?", "No. Docling + RapidOCR + deterministic rules run out of the box without any GPU or API key. A Vision LLM is optional for complex or handwritten scans."),
            ("How do I use MCP without Claude Desktop?", "Use the built-in 'MCP Tools' tab in the Studio Web UI at http://localhost:8000, or connect VS Code, Cursor, or Windsurf using mcp_client_configs.json."),
            ("How do I start everything with one command?", "Run `python run.py` (or `python run.py --streamlit` to also boot Streamlit)."),
            ("What happens when I click Approve?", "Your corrected JSON is validated, stored in SQLite, and indexed in sqlite-vec for future few-shot RAG retrieval."),
        ]
        for q, a in faqs:
            with st.expander(q):
                st.write(a)


if __name__ == "__main__":
    main()
