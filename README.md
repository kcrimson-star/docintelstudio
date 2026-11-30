# Document Intelligence & Extraction Agent

Production-ready, end-to-end multimodal Document Intelligence & Extraction Agent powered by **Docling**, **Instructor + Pydantic**, **LangGraph**, **sqlite-vec / FAISS**, **FastAPI**, **MCP (Official Python SDK)**, and **Streamlit**.

## Overview Video

![DocIntel Studio Workbench](brag-output/brag.jpg)

- Watch the walkthrough video: [brag-output/brag.mp4](brag-output/brag.mp4) (also mirrored at [docs/demo.mp4](docs/demo.mp4), `1920×1080`, `30fps`, H.264 + AAC)
- Composition source & plan: [brag-output/brag-plan.md](brag-output/brag-plan.md) · [brag-output/composition/](brag-output/composition/)

## Architecture

- **M1 – Ingestion, Parsing & OCR** (`app/ingestion/parser.py`):
  - Primary parsing with Docling `DocumentConverter` (`PdfPipelineOptions(do_ocr=True, do_table_structure=True)` and `TableFormerMode.ACCURATE`).
  - Fallbacks: `camelot-py` for complex tables, `pytesseract` / `RapidOCR` for scanned images, `python-docx` for DOCX, and `pypdf` for large PDFs.
  - Guardrails: rejects unsupported file extensions, encrypted/password-protected PDFs, blurred image scans (Laplacian variance check), and PDFs exceeding `DOC_INTEL_MAX_PAGES` (100).
- **M2 – Document Classifier** (`app/pipeline/classifier.py`):
  - Classifies into `invoice`, `purchase_order`, `contract`, `kyc_form`, `bank_statement`, `loan_application`, or any dynamically registered schema with a confidence score.
- **M3 – Schema Extractor, Validator & Confidence** (`app/pipeline/extractor.py`, `app/pipeline/validator.py`, `app/pipeline/confidence.py`, `app/pipeline/graph.py`):
  - Stateful LangGraph workflow (`classify -> retrieve_context -> extract -> validate -> should_retry -> confidence`).
  - Mandatory Pydantic + business validation rules (15-char GSTIN regex, `total_amount == sum(line_items) + tax_amount`, date ordering such as `due_date >= invoice_date`, PAN regex, bank balance reconciliation).
  - Self-correction loop feeding validation errors back into the LLM/Instructor prompt up to `max_retries`.
  - Per-field confidence scoring combining token logprobs (when available) with text/table grounding.
- **M4 – RAG Example Store & Field Definition Guide** (`app/rag/vector_store.py`):
  - `sqlite-vec` (and optional `faiss`) vector index over the Field Definition Guide and human-approved `(raw_document_context, corrected_json)` pairs.
- **M5 – FastAPI Service & MCP Server** (`app/api/main.py`, `app/mcp_server/server.py`):
  - FastAPI endpoints: `/upload`, `/batch`, `/documents`, `/documents/{id}/approve`, `/documents/{id}/export/{fmt}` (`json`, `csv`, `xlsx`), `/compare_contracts`, `/integrations/push_erp/{id}`, `/schemas`.
  - MCP Server (`MCPServer` from `mcp` v2 SDK) exposing `classify_document`, `extract_fields`, and `list_schemas`.
- **M6 – Streamlit Review Console** (`app/ui/streamlit_app.py`):
  - Interactive review queue with color-coded per-field confidence bars, inline field editing, one-click approval into the M4 Example Store, contract diff, and JSON/CSV/Excel export.

## Dynamic Schema Extension

1. Add a new Pydantic class inheriting from `BaseDocumentSchema` in `app/schemas/<new_type>.py` (see [loan_application.py](app/schemas/loan_application.py)).
2. Register `"<new_type>": "app.schemas.<new_type>:<ClassName>"` in `Settings.schema_registry_modules` in [app/config.py](app/config.py).

## Running the Services

### Unified Single-Command Startup (Recommended)

```powershell
# Launches FastAPI + DocIntel Studio Web UI on http://localhost:8000 and opens your browser
.\.venv\Scripts\python.exe run.py
# Or double-click start.bat on Windows

# Include the optional Streamlit UI on http://localhost:8501 as well:
.\.venv\Scripts\python.exe run.py --streamlit
```

### Individual Components

```powershell
# FastAPI backend + Studio UI only
.\.venv\Scripts\uvicorn.exe app.api.main:app --reload --port 8000

# Streamlit Review UI only
.\.venv\Scripts\streamlit.exe run app/ui/streamlit_app.py

# MCP Server (stdio) — compatible with VS Code, Cursor, Windsurf, Antigravity, or Claude Desktop
.\.venv\Scripts\python.exe -m app.mcp_server.server
```

## Golden Dataset Evaluation & Tests

```powershell
# Generate 50 labelled golden documents (PDF, DOCX, PNG)
.\.venv\Scripts\python.exe scripts/generate_golden.py

# Compute field-level precision, recall, F1, and time per page
.\.venv\Scripts\python.exe scripts/eval_golden.py

# Run full pytest suite
.\.venv\Scripts\pytest.exe -v
```
