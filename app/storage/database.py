"""SQLite database repository for processed documents and review state."""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from app.config import settings


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class DocumentRepository:
    """Thread-safe SQLite repository for document metadata, extractions, and approvals."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        self.db_path = Path(db_path or settings.doc_intel_db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    file_type TEXT NOT NULL,
                    page_count INTEGER NOT NULL DEFAULT 1,
                    parser_backend TEXT NOT NULL DEFAULT 'docling',
                    doc_type TEXT NOT NULL DEFAULT 'unknown',
                    doc_type_confidence REAL NOT NULL DEFAULT 0.0,
                    status TEXT NOT NULL DEFAULT 'pending_review',
                    raw_text TEXT NOT NULL DEFAULT '',
                    tables_json TEXT NOT NULL DEFAULT '[]',
                    extracted_json TEXT NOT NULL DEFAULT '{}',
                    corrected_json TEXT,
                    field_confidences_json TEXT NOT NULL DEFAULT '{}',
                    validation_errors_json TEXT NOT NULL DEFAULT '[]',
                    retry_count INTEGER NOT NULL DEFAULT 0,
                    processing_time_seconds REAL NOT NULL DEFAULT 0.0,
                    time_per_page_seconds REAL NOT NULL DEFAULT 0.0,
                    error_message TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS correction_examples (
                    id TEXT PRIMARY KEY,
                    doc_id TEXT,
                    doc_type TEXT NOT NULL,
                    raw_context TEXT NOT NULL,
                    corrected_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )

    def create_or_update_document(self, record: Dict[str, Any]) -> Dict[str, Any]:
        """Insert or update a document record and return the stored dictionary."""
        doc_id = record.get("id") or str(uuid.uuid4())
        now = _utc_now()
        existing = self.get_document(doc_id)
        created_at = existing["created_at"] if existing else now

        payload = {
            "id": doc_id,
            "filename": record["filename"],
            "file_path": str(record["file_path"]),
            "file_type": record["file_type"],
            "page_count": int(record.get("page_count", 1)),
            "parser_backend": record.get("parser_backend", "docling"),
            "doc_type": record.get("doc_type", "unknown"),
            "doc_type_confidence": float(record.get("doc_type_confidence", 0.0)),
            "status": record.get("status", "pending_review"),
            "raw_text": record.get("raw_text", ""),
            "tables_json": json.dumps(record.get("tables", []), default=str),
            "extracted_json": json.dumps(record.get("extracted_data", {}), default=str),
            "corrected_json": (
                json.dumps(record["corrected_data"], default=str)
                if record.get("corrected_data") is not None
                else None
            ),
            "field_confidences_json": json.dumps(record.get("field_confidences", {}), default=str),
            "validation_errors_json": json.dumps(record.get("validation_errors", []), default=str),
            "retry_count": int(record.get("retry_count", 0)),
            "processing_time_seconds": float(record.get("processing_time_seconds", 0.0)),
            "time_per_page_seconds": float(record.get("time_per_page_seconds", 0.0)),
            "error_message": record.get("error_message"),
            "created_at": created_at,
            "updated_at": now,
        }

        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    id, filename, file_path, file_type, page_count, parser_backend,
                    doc_type, doc_type_confidence, status, raw_text, tables_json,
                    extracted_json, corrected_json, field_confidences_json,
                    validation_errors_json, retry_count, processing_time_seconds,
                    time_per_page_seconds, error_message, created_at, updated_at
                ) VALUES (
                    :id, :filename, :file_path, :file_type, :page_count, :parser_backend,
                    :doc_type, :doc_type_confidence, :status, :raw_text, :tables_json,
                    :extracted_json, :corrected_json, :field_confidences_json,
                    :validation_errors_json, :retry_count, :processing_time_seconds,
                    :time_per_page_seconds, :error_message, :created_at, :updated_at
                )
                ON CONFLICT(id) DO UPDATE SET
                    filename=excluded.filename,
                    file_path=excluded.file_path,
                    file_type=excluded.file_type,
                    page_count=excluded.page_count,
                    parser_backend=excluded.parser_backend,
                    doc_type=excluded.doc_type,
                    doc_type_confidence=excluded.doc_type_confidence,
                    status=excluded.status,
                    raw_text=excluded.raw_text,
                    tables_json=excluded.tables_json,
                    extracted_json=excluded.extracted_json,
                    corrected_json=excluded.corrected_json,
                    field_confidences_json=excluded.field_confidences_json,
                    validation_errors_json=excluded.validation_errors_json,
                    retry_count=excluded.retry_count,
                    processing_time_seconds=excluded.processing_time_seconds,
                    time_per_page_seconds=excluded.time_per_page_seconds,
                    error_message=excluded.error_message,
                    updated_at=excluded.updated_at
                """,
                payload,
            )
        return self.get_document(doc_id)  # type: ignore[return-value]

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "id": row["id"],
            "filename": row["filename"],
            "file_path": row["file_path"],
            "file_type": row["file_type"],
            "page_count": row["page_count"],
            "parser_backend": row["parser_backend"],
            "doc_type": row["doc_type"],
            "doc_type_confidence": row["doc_type_confidence"],
            "status": row["status"],
            "raw_text": row["raw_text"],
            "tables": json.loads(row["tables_json"] or "[]"),
            "extracted_data": json.loads(row["extracted_json"] or "{}"),
            "corrected_data": json.loads(row["corrected_json"]) if row["corrected_json"] else None,
            "field_confidences": json.loads(row["field_confidences_json"] or "{}"),
            "validation_errors": json.loads(row["validation_errors_json"] or "[]"),
            "retry_count": row["retry_count"],
            "processing_time_seconds": row["processing_time_seconds"],
            "time_per_page_seconds": row["time_per_page_seconds"],
            "error_message": row["error_message"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def get_document(self, doc_id: str) -> Optional[Dict[str, Any]]:
        """Fetch a single document by ID."""
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
        return self._row_to_dict(row) if row else None

    def list_documents(self, status: Optional[str] = None, limit: int = 100) -> List[Dict[str, Any]]:
        """List documents ordered by most recently updated."""
        with self.connect() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM documents WHERE status = ? ORDER BY updated_at DESC LIMIT ?",
                    (status, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM documents ORDER BY updated_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def approve_document(
        self,
        doc_id: str,
        corrected_data: Dict[str, Any],
        doc_type: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Mark a document approved with human-corrected data and save a correction example."""
        existing = self.get_document(doc_id)
        if not existing:
            raise KeyError(f"Document '{doc_id}' not found.")

        final_doc_type = doc_type or existing["doc_type"]
        now = _utc_now()
        corrected_str = json.dumps(corrected_data, default=str)

        with self.connect() as conn:
            conn.execute(
                """
                UPDATE documents
                SET corrected_json = ?, doc_type = ?, status = 'approved',
                    validation_errors_json = '[]', updated_at = ?
                WHERE id = ?
                """,
                (corrected_str, final_doc_type, now, doc_id),
            )
            conn.execute(
                """
                INSERT INTO correction_examples (id, doc_id, doc_type, raw_context, corrected_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    str(uuid.uuid4()),
                    doc_id,
                    final_doc_type,
                    existing["raw_text"][:4000],
                    corrected_str,
                    now,
                ),
            )
        return self.get_document(doc_id)  # type: ignore[return-value]

    def list_correction_examples(self, doc_type: Optional[str] = None) -> List[Dict[str, Any]]:
        """List stored human-corrected examples."""
        with self.connect() as conn:
            if doc_type:
                rows = conn.execute(
                    "SELECT * FROM correction_examples WHERE doc_type = ? ORDER BY created_at DESC",
                    (doc_type,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM correction_examples ORDER BY created_at DESC"
                ).fetchall()
        return [
            {
                "id": r["id"],
                "doc_id": r["doc_id"],
                "doc_type": r["doc_type"],
                "raw_context": r["raw_context"],
                "corrected_json": json.loads(r["corrected_json"]),
                "created_at": r["created_at"],
            }
            for r in rows
        ]
