"""M5: FastAPI REST service exposing upload, batch, review approval, export, contract diff, and ERP stub."""

from __future__ import annotations

import json
import logging
import shutil
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import HTMLResponse, Response
from mcp import Client
from pydantic import BaseModel, Field

from app.config import settings
from app.ingestion.parser import (
    BlurredScanError,
    DocumentIngestionError,
    PageLimitExceededError,
    PasswordProtectedPDFError,
    UnsupportedFileTypeError,
)
from app.pipeline.graph import DocumentIntelligencePipeline
from app.pipeline.validator import validate_extracted_payload
from app.rag.vector_store import VectorExampleStore
from app.schemas.registry import schema_registry
from app.services.extras import compare_contract_clauses, export_document_bytes, push_invoice_to_erp_stub
from app.storage.database import DocumentRepository

logger = logging.getLogger(__name__)


class ApproveRequest(BaseModel):
    """Payload submitted by human reviewer to approve or fix extracted fields."""

    corrected_data: Dict[str, Any]
    doc_type: Optional[str] = None


class BatchRequest(BaseModel):
    """Directory batch processing request."""

    directory: str
    doc_type: str = "auto"
    recursive: bool = False


class ERPPushRequest(BaseModel):
    """Request payload for ERP/Google Sheets integration stub."""

    target_system: str = Field(default="google_sheets", description="'google_sheets' or 'mock_erp'")
    webhook_url: Optional[str] = None


class MCPCallRequest(BaseModel):
    """Request payload to invoke an MCP tool through the official MCP Client/Server protocol."""

    tool: str
    arguments: Dict[str, Any] = Field(default_factory=dict)


class LLMSettingsRequest(BaseModel):
    """Runtime update payload for LLM provider selection and API credentials."""

    provider: Optional[str] = Field(
        default=None,
        description="'auto', 'groq', 'anthropic', 'openai', 'ollama', or 'heuristic'",
    )
    groq_api_key: Optional[str] = None
    groq_model: Optional[str] = None
    clear_groq_key: bool = False
    anthropic_api_key: Optional[str] = None
    anthropic_model: Optional[str] = None
    clear_anthropic_key: bool = False
    openai_api_key: Optional[str] = None
    openai_model: Optional[str] = None
    clear_openai_key: bool = False
    ollama_base_url: Optional[str] = None
    ollama_model: Optional[str] = None


_VALID_PROVIDERS = {"auto", "groq", "anthropic", "openai", "ollama", "heuristic"}


def _mask_secret(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    if len(value) <= 8:
        return "****"
    return f"{value[:4]}...{value[-4:]}"


def _upsert_env_file(env_path: Path, updates: Dict[str, str]) -> None:
    """Safely update or insert key-value entries in a .env file while keeping comments intact."""
    clean_updates = {
        k: v.replace("\r", "").replace("\n", "").strip()
        for k, v in updates.items()
    }
    lines: List[str] = []
    seen: set[str] = set()
    if env_path.exists():
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            stripped = raw_line.strip()
            if stripped and not stripped.startswith("#") and "=" in stripped:
                key = stripped.split("=", 1)[0].strip()
                if key in clean_updates:
                    lines.append(f"{key}={clean_updates[key]}")
                    seen.add(key)
                    continue
            lines.append(raw_line)
    for key, val in clean_updates.items():
        if key not in seen:
            lines.append(f"{key}={val}")
    env_path.parent.mkdir(parents=True, exist_ok=True)
    env_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def _build_llm_status(llm_manager: Any) -> Dict[str, Any]:
    return {
        "active_provider": llm_manager.resolve_provider(),
        "active_model": llm_manager.active_model(),
        "configured_provider": settings.doc_intel_llm_provider,
        "agent_architecture": "LangGraph StateGraph (classify -> retrieve_context -> extract -> validate -> confidence)",
        "has_groq_key": bool(settings.groq_api_key),
        "groq_key_preview": _mask_secret(settings.groq_api_key),
        "groq_model": settings.groq_model,
        "has_anthropic_key": bool(settings.anthropic_api_key),
        "anthropic_key_preview": _mask_secret(settings.anthropic_api_key),
        "anthropic_model": settings.anthropic_model,
        "has_openai_key": bool(settings.openai_api_key),
        "openai_key_preview": _mask_secret(settings.openai_api_key),
        "openai_model": settings.openai_model,
        "ollama_base_url": settings.ollama_base_url,
        "ollama_model": settings.ollama_model,
    }


def create_app(
    repo: Optional[DocumentRepository] = None,
    vector_store: Optional[VectorExampleStore] = None,
    pipeline: Optional[DocumentIntelligencePipeline] = None,
    env_path: Optional[Path] = None,
) -> FastAPI:
    """Create and configure the FastAPI application with injectable dependencies for testing."""
    app = FastAPI(
        title="Document Intelligence & Extraction Agent",
        version="0.1.0",
        description="End-to-end multimodal document ingestion, LangGraph extraction, self-correction, and HITL review API.",
    )

    doc_repo = repo or DocumentRepository()
    rag_store = vector_store or VectorExampleStore(db_path=doc_repo.db_path)
    agent_pipeline = pipeline or DocumentIntelligencePipeline(vector_store=rag_store)

    app.state.repo = doc_repo
    app.state.rag_store = rag_store
    app.state.pipeline = agent_pipeline
    resolved_env_path = env_path or Path(".env")

    web_index = Path(__file__).resolve().parents[1] / "web" / "index.html"

    @app.get("/", response_class=HTMLResponse)
    def serve_console() -> HTMLResponse:
        if web_index.exists():
            return HTMLResponse(content=web_index.read_text(encoding="utf-8"))
        return HTMLResponse(content="<h1>DocIntel API Online</h1><p>Open /docs for Swagger UI.</p>")

    @app.get("/mcp/tools")
    async def mcp_list_tools() -> Dict[str, Any]:
        from app.mcp_server.server import mcp as mcp_server

        async with Client(mcp_server) as client:
            tools_res = await client.list_tools()
        return {
            "tools": [
                {"name": t.name, "description": t.description, "inputSchema": t.input_schema}
                for t in tools_res.tools
            ]
        }

    @app.post("/mcp/call")
    async def mcp_call_tool(req: MCPCallRequest) -> Dict[str, Any]:
        from app.mcp_server.server import mcp as mcp_server

        try:
            async with Client(mcp_server) as client:
                result = await client.call_tool(req.tool, req.arguments)
            if getattr(result, "structuredContent", None) is not None:
                return {"tool": req.tool, "result": result.structuredContent}
            texts = [c.text for c in (result.content or []) if hasattr(c, "text")]
            joined = "\n".join(texts).strip()
            try:
                return {"tool": req.tool, "result": json.loads(joined)}
            except Exception:
                return {"tool": req.tool, "result": joined}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"MCP call failed: {exc}") from exc

    @app.get("/health")
    def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "registered_schemas": schema_registry.list_types(),
            "llm_provider": agent_pipeline.llm_manager.resolve_provider(),
            "active_model": agent_pipeline.llm_manager.active_model(),
            "agent_architecture": "LangGraph StateGraph",
        }

    @app.get("/settings/llm")
    def get_llm_settings() -> Dict[str, Any]:
        return _build_llm_status(agent_pipeline.llm_manager)

    @app.post("/settings/llm")
    def update_llm_settings(req: LLMSettingsRequest) -> Dict[str, Any]:
        env_updates: Dict[str, str] = {}
        if req.provider is not None:
            normalized_provider = req.provider.strip().lower()
            if normalized_provider not in _VALID_PROVIDERS:
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid provider '{req.provider}'. Choose from {sorted(_VALID_PROVIDERS)}.",
                )
            settings.doc_intel_llm_provider = normalized_provider
            env_updates["DOC_INTEL_LLM_PROVIDER"] = normalized_provider

        if req.clear_groq_key:
            settings.groq_api_key = ""
            env_updates["GROQ_API_KEY"] = ""
        elif req.groq_api_key is not None and req.groq_api_key.strip():
            settings.groq_api_key = req.groq_api_key.strip()
            env_updates["GROQ_API_KEY"] = settings.groq_api_key

        if req.groq_model is not None and req.groq_model.strip():
            settings.groq_model = req.groq_model.strip()
            env_updates["GROQ_MODEL"] = settings.groq_model

        if req.clear_anthropic_key:
            settings.anthropic_api_key = ""
            env_updates["ANTHROPIC_API_KEY"] = ""
        elif req.anthropic_api_key is not None and req.anthropic_api_key.strip():
            settings.anthropic_api_key = req.anthropic_api_key.strip()
            env_updates["ANTHROPIC_API_KEY"] = settings.anthropic_api_key

        if req.anthropic_model is not None and req.anthropic_model.strip():
            settings.anthropic_model = req.anthropic_model.strip()
            env_updates["ANTHROPIC_MODEL"] = settings.anthropic_model

        if req.clear_openai_key:
            settings.openai_api_key = ""
            env_updates["OPENAI_API_KEY"] = ""
        elif req.openai_api_key is not None and req.openai_api_key.strip():
            settings.openai_api_key = req.openai_api_key.strip()
            env_updates["OPENAI_API_KEY"] = settings.openai_api_key

        if req.openai_model is not None and req.openai_model.strip():
            settings.openai_model = req.openai_model.strip()
            env_updates["OPENAI_MODEL"] = settings.openai_model

        if req.ollama_base_url is not None and req.ollama_base_url.strip():
            settings.ollama_base_url = req.ollama_base_url.strip()
            env_updates["OLLAMA_BASE_URL"] = settings.ollama_base_url

        if req.ollama_model is not None and req.ollama_model.strip():
            settings.ollama_model = req.ollama_model.strip()
            env_updates["OLLAMA_MODEL"] = settings.ollama_model

        if env_updates:
            _upsert_env_file(resolved_env_path, env_updates)

        return _build_llm_status(agent_pipeline.llm_manager)

    @app.get("/schemas")
    def list_schemas() -> Dict[str, Any]:
        return {"schemas": schema_registry.list_metadata()}

    @app.post("/upload")
    async def upload_document(
        file: UploadFile = File(...),
        doc_type: str = Form(default="auto"),
    ) -> Dict[str, Any]:
        filename = Path(file.filename or "upload.bin").name
        doc_id = str(uuid.uuid4())
        settings.ensure_directories()
        dest_path = settings.doc_intel_upload_dir / f"{doc_id}_{filename}"

        with dest_path.open("wb") as out:
            shutil.copyfileobj(file.file, out)

        try:
            state = agent_pipeline.run_on_file(
                file_path=str(dest_path),
                document_id=doc_id,
                doc_type_hint=doc_type,
            )
        except UnsupportedFileTypeError as exc:
            dest_path.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except (PasswordProtectedPDFError, PageLimitExceededError, BlurredScanError, DocumentIngestionError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        record = doc_repo.create_or_update_document(
            {
                "id": doc_id,
                "filename": filename,
                "file_path": str(dest_path),
                "file_type": state.get("file_type", dest_path.suffix.lstrip(".")),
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
                "error_message": state.get("error_message"),
            }
        )
        return record

    @app.post("/batch")
    def batch_process(req: BatchRequest) -> Dict[str, Any]:
        target_dir = Path(req.directory)
        if not target_dir.exists() or not target_dir.is_dir():
            raise HTTPException(status_code=404, detail=f"Directory not found: {req.directory}")

        iterator = target_dir.rglob("*") if req.recursive else target_dir.iterdir()
        files = sorted(
            p for p in iterator if p.is_file() and p.suffix.lower() in settings.supported_extensions
        )

        processed: List[Dict[str, Any]] = []
        failed: List[Dict[str, str]] = []

        for fpath in files:
            doc_id = str(uuid.uuid4())
            try:
                state = agent_pipeline.run_on_file(file_path=str(fpath), document_id=doc_id, doc_type_hint=req.doc_type)
                rec = doc_repo.create_or_update_document(
                    {
                        "id": doc_id,
                        "filename": fpath.name,
                        "file_path": str(fpath),
                        "file_type": state.get("file_type", fpath.suffix.lstrip(".")),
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
                        "error_message": state.get("error_message"),
                    }
                )
                processed.append(rec)
            except Exception as exc:
                failed.append({"filename": fpath.name, "error": str(exc)})

        return {
            "total_files": len(files),
            "succeeded": len(processed),
            "failed_count": len(failed),
            "documents": processed,
            "failed": failed,
        }

    @app.get("/documents")
    def list_documents(
        status: Optional[str] = Query(default=None),
        limit: int = Query(default=100, ge=1, le=500),
    ) -> Dict[str, Any]:
        docs = doc_repo.list_documents(status=status, limit=limit)
        return {"documents": docs, "count": len(docs)}

    @app.get("/documents/{doc_id}")
    def get_document(doc_id: str) -> Dict[str, Any]:
        doc = doc_repo.get_document(doc_id)
        if not doc:
            raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
        return doc

    @app.post("/documents/{doc_id}/approve")
    def approve_document(doc_id: str, req: ApproveRequest) -> Dict[str, Any]:
        existing = doc_repo.get_document(doc_id)
        if not existing:
            raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")

        final_type = req.doc_type or existing["doc_type"]
        is_valid, errors, normalized = validate_extracted_payload(final_type, req.corrected_data)
        if not is_valid:
            raise HTTPException(status_code=422, detail={"validation_errors": errors})

        updated = doc_repo.approve_document(
            doc_id=doc_id,
            corrected_data=normalized,
            doc_type=final_type,
        )
        # Persist approved correction to M4 Vector Example Store for future few-shot RAG retrieval
        rag_store.add_corrected_example(
            doc_type=final_type,
            raw_document_context=existing.get("raw_text", ""),
            corrected_json=normalized,
            example_id=f"example::{final_type}::{doc_id}",
        )
        return updated

    @app.get("/documents/{doc_id}/export/{fmt}")
    def export_document(doc_id: str, fmt: str) -> Response:
        doc = doc_repo.get_document(doc_id)
        if not doc:
            raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
        try:
            content, media_type, fname = export_document_bytes(doc, fmt)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return Response(
            content=content,
            media_type=media_type,
            headers={"Content-Disposition": f'attachment; filename="{fname}"'},
        )

    @app.post("/compare_contracts")
    async def compare_contracts(
        file_a: UploadFile = File(...),
        file_b: UploadFile = File(...),
    ) -> Dict[str, Any]:
        settings.ensure_directories()
        tmp_paths: List[Path] = []
        try:
            for up in (file_a, file_b):
                fname = Path(up.filename or "contract.pdf").name
                dest = settings.doc_intel_upload_dir / f"diff_{uuid.uuid4()}_{fname}"
                with dest.open("wb") as out:
                    shutil.copyfileobj(up.file, out)
                tmp_paths.append(dest)

            state_a = agent_pipeline.run_on_file(str(tmp_paths[0]), doc_type_hint="contract")
            state_b = agent_pipeline.run_on_file(str(tmp_paths[1]), doc_type_hint="contract")
            return compare_contract_clauses(
                state_a.get("extracted_data", {}),
                state_b.get("extracted_data", {}),
            )
        except DocumentIngestionError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        finally:
            for p in tmp_paths:
                p.unlink(missing_ok=True)

    @app.post("/integrations/push_erp/{doc_id}")
    def push_erp(doc_id: str, req: Optional[ERPPushRequest] = None) -> Dict[str, Any]:
        doc = doc_repo.get_document(doc_id)
        if not doc:
            raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
        body = req or ERPPushRequest()
        return push_invoice_to_erp_stub(
            doc_record=doc,
            target_system=body.target_system,
            webhook_url=body.webhook_url,
        )

    return app


app = create_app()
