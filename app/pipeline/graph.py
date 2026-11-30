"""LangGraph stateful workflow orchestrating classification, RAG retrieval, extraction, validation, and retry loop."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Literal, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

from app.config import settings
from app.ingestion.parser import DocumentParser, ParsedDocument
from app.llm.client import LLMClientManager
from app.pipeline.classifier import classify_document
from app.pipeline.confidence import compute_field_confidences
from app.pipeline.extractor import ExtractorHook, extract_fields_for_document
from app.pipeline.validator import validate_extracted_payload
from app.rag.vector_store import VectorExampleStore


class ExtractionState(TypedDict, total=False):
    """Stateful payload carried across LangGraph nodes."""

    document_id: str
    file_path: str
    filename: str
    file_type: str
    page_count: int
    parser_backend: str
    raw_text: str
    tables: List[Dict[str, Any]]
    page_images_b64: List[str]
    doc_type: str
    doc_type_confidence: float
    classification_rationale: str
    rag_context: Dict[str, Any]
    extracted_data: Dict[str, Any]
    field_confidences: Dict[str, float]
    validation_errors: List[str]
    retry_count: int
    max_retries: int
    status: str
    processing_time_seconds: float
    time_per_page_seconds: float
    error_message: Optional[str]
    _raw_completion: Any


class DocumentIntelligencePipeline:
    """End-to-end stateful LangGraph extraction & self-correction pipeline."""

    def __init__(
        self,
        parser: Optional[DocumentParser] = None,
        vector_store: Optional[VectorExampleStore] = None,
        llm_manager: Optional[LLMClientManager] = None,
        extractor_hook: Optional[ExtractorHook] = None,
    ) -> None:
        self.parser = parser or DocumentParser()
        self.vector_store = vector_store or VectorExampleStore()
        self.llm_manager = llm_manager or LLMClientManager()
        self.extractor_hook = extractor_hook
        self.graph = self._build_graph()

    def _classify_node(self, state: ExtractionState) -> Dict[str, Any]:
        # Respect explicit doc_type override if supplied by caller
        if state.get("doc_type") and state["doc_type"] != "auto":
            return {
                "doc_type": state["doc_type"],
                "doc_type_confidence": state.get("doc_type_confidence", 1.0),
                "classification_rationale": "Explicitly specified by caller.",
            }

        result = classify_document(
            text=state.get("raw_text", ""),
            images_b64=state.get("page_images_b64"),
            llm_manager=self.llm_manager,
        )
        return {
            "doc_type": result.doc_type,
            "doc_type_confidence": result.confidence,
            "classification_rationale": result.rationale,
        }

    def _retrieve_context_node(self, state: ExtractionState) -> Dict[str, Any]:
        ctx = self.vector_store.retrieve_extraction_context(
            doc_type=state["doc_type"],
            document_text=state.get("raw_text", ""),
            top_k_examples=3,
            top_k_guides=10,
        )
        return {"rag_context": ctx}

    def _extract_node(self, state: ExtractionState) -> Dict[str, Any]:
        retry_count = state.get("retry_count", 0)
        try:
            extracted, completion = extract_fields_for_document(
                doc_type=state["doc_type"],
                raw_text=state.get("raw_text", ""),
                tables=state.get("tables", []),
                images_b64=state.get("page_images_b64", []),
                rag_context=state.get("rag_context", {}),
                validation_errors=state.get("validation_errors", []),
                retry_count=retry_count,
                llm_manager=self.llm_manager,
                custom_hook=self.extractor_hook,
            )
            return {
                "extracted_data": extracted,
                "_raw_completion": completion,
                "error_message": None,
            }
        except Exception as exc:
            return {
                "extracted_data": state.get("extracted_data", {}),
                "validation_errors": [str(exc)],
                "error_message": str(exc),
            }

    def _validate_node(self, state: ExtractionState) -> Dict[str, Any]:
        is_valid, errors, normalized = validate_extracted_payload(
            doc_type=state["doc_type"],
            payload=state.get("extracted_data", {}),
        )
        retry_count = state.get("retry_count", 0)
        if not is_valid:
            retry_count += 1
        return {
            "extracted_data": normalized,
            "validation_errors": errors,
            "retry_count": retry_count,
        }

    @staticmethod
    def _should_retry(state: ExtractionState) -> Literal["retry", "finish"]:
        errors = state.get("validation_errors") or []
        retries = state.get("retry_count", 0)
        max_retries = state.get("max_retries", settings.doc_intel_max_retries)
        if errors and retries < max_retries:
            return "retry"
        return "finish"

    def _confidence_node(self, state: ExtractionState) -> Dict[str, Any]:
        confidences = compute_field_confidences(
            extracted_data=state.get("extracted_data", {}),
            raw_text=state.get("raw_text", ""),
            tables=state.get("tables", []),
            validation_errors=state.get("validation_errors", []),
            completion=state.get("_raw_completion"),
        )
        status = "pending_review"
        return {
            "field_confidences": confidences,
            "status": status,
        }

    def _build_graph(self):
        builder = StateGraph(ExtractionState)
        builder.add_node("classify", self._classify_node)
        builder.add_node("retrieve_context", self._retrieve_context_node)
        builder.add_node("extract", self._extract_node)
        builder.add_node("validate", self._validate_node)
        builder.add_node("confidence", self._confidence_node)

        builder.add_edge(START, "classify")
        builder.add_edge("classify", "retrieve_context")
        builder.add_edge("retrieve_context", "extract")
        builder.add_edge("extract", "validate")
        builder.add_conditional_edges(
            "validate",
            self._should_retry,
            {
                "retry": "extract",
                "finish": "confidence",
            },
        )
        builder.add_edge("confidence", END)
        return builder.compile()

    def run_on_parsed(
        self,
        parsed: ParsedDocument,
        document_id: str = "",
        doc_type_hint: str = "auto",
        max_retries: Optional[int] = None,
    ) -> ExtractionState:
        """Execute the LangGraph pipeline on an already-parsed document."""
        start = time.perf_counter()
        initial_state: ExtractionState = {
            "document_id": document_id,
            "file_path": str(parsed.file_path),
            "filename": parsed.filename,
            "file_type": parsed.file_type,
            "page_count": parsed.page_count,
            "parser_backend": parsed.parser_backend,
            "raw_text": parsed.markdown_text or parsed.raw_text,
            "tables": parsed.tables,
            "page_images_b64": parsed.page_images_b64,
            "doc_type": doc_type_hint or "auto",
            "validation_errors": [],
            "retry_count": 0,
            "max_retries": max_retries if max_retries is not None else settings.doc_intel_max_retries,
        }
        final_state: ExtractionState = self.graph.invoke(initial_state)
        total_time = round(parsed.parse_time_seconds + (time.perf_counter() - start), 4)
        per_page = round(total_time / max(parsed.page_count, 1), 4)
        final_state["processing_time_seconds"] = total_time
        final_state["time_per_page_seconds"] = per_page
        final_state.pop("_raw_completion", None)
        return final_state

    def run_on_file(
        self,
        file_path: str,
        document_id: str = "",
        doc_type_hint: str = "auto",
        use_docling: Optional[bool] = None,
        max_retries: Optional[int] = None,
    ) -> ExtractionState:
        """Parse a file from disk (M1) and run the full LangGraph pipeline (M2-M4)."""
        parsed = self.parser.parse(file_path, use_docling=use_docling)
        return self.run_on_parsed(
            parsed=parsed,
            document_id=document_id,
            doc_type_hint=doc_type_hint,
            max_retries=max_retries,
        )
