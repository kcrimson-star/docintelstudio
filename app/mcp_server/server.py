"""M5: Official Python MCP Server exposing classify_document, extract_fields, and list_schemas."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from mcp.server.mcpserver import MCPServer

from app.ingestion.parser import DocumentParser
from app.pipeline.classifier import classify_document as run_classifier
from app.pipeline.graph import DocumentIntelligencePipeline
from app.schemas.registry import schema_registry

mcp = MCPServer(
    name="doc-intel-agent",
    title="Document Intelligence & Extraction Agent",
    description="Classify documents, extract validated Pydantic schemas with RAG context, and inspect registered schemas.",
)

_parser = DocumentParser()
_pipeline = DocumentIntelligencePipeline(parser=_parser)


@mcp.tool()
def classify_document(file_path: Optional[str] = None, text: Optional[str] = None) -> Dict[str, Any]:
    """
    Classify a document file (PDF, JPG/PNG, DOCX) or raw document text into a registered document type.

    Args:
        file_path: Optional path to a local PDF, image, or DOCX file.
        text: Optional raw document text when classifying text directly.
    """
    if not file_path and not text:
        raise ValueError("Either 'file_path' or 'text' must be provided.")

    images_b64: List[str] = []
    content = text or ""
    if file_path:
        parsed = _parser.parse(file_path)
        content = parsed.markdown_text or parsed.raw_text
        images_b64 = parsed.page_images_b64

    res = run_classifier(text=content, images_b64=images_b64, llm_manager=_pipeline.llm_manager)
    return {
        "doc_type": res.doc_type,
        "confidence": res.confidence,
        "rationale": res.rationale,
    }


@mcp.tool()
def extract_fields(
    file_path: Optional[str] = None,
    text: Optional[str] = None,
    doc_type: str = "auto",
) -> Dict[str, Any]:
    """
    Extract and validate structured fields for a document file or raw text using the LangGraph pipeline.

    Args:
        file_path: Optional path to a local PDF, image, or DOCX file.
        text: Optional raw document text when extracting from text directly.
        doc_type: Document type override (e.g., 'invoice') or 'auto' to auto-classify.
    """
    if not file_path and not text:
        raise ValueError("Either 'file_path' or 'text' must be provided.")

    if file_path:
        state = _pipeline.run_on_file(file_path=file_path, doc_type_hint=doc_type)
    else:
        from pathlib import Path
        from app.ingestion.parser import ParsedDocument

        parsed = ParsedDocument(
            file_path=Path("inline_text.txt"),
            filename="inline_text.txt",
            file_type="txt",
            page_count=1,
            raw_text=text or "",
            markdown_text=text or "",
            parser_backend="inline_text",
        )
        state = _pipeline.run_on_parsed(parsed=parsed, doc_type_hint=doc_type)

    return {
        "doc_type": state.get("doc_type"),
        "doc_type_confidence": state.get("doc_type_confidence"),
        "extracted_data": state.get("extracted_data", {}),
        "field_confidences": state.get("field_confidences", {}),
        "validation_errors": state.get("validation_errors", []),
        "retry_count": state.get("retry_count", 0),
        "processing_time_seconds": state.get("processing_time_seconds", 0.0),
        "time_per_page_seconds": state.get("time_per_page_seconds", 0.0),
    }


@mcp.tool()
def list_schemas() -> Dict[str, Any]:
    """List all dynamically registered document schemas, descriptions, and field definitions."""
    schemas = schema_registry.list_metadata()
    return {"count": len(schemas), "schemas": schemas}


if __name__ == "__main__":
    mcp.run(transport="stdio")
