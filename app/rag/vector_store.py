"""M4: Vector index (sqlite-vec + FAISS) over human-corrected examples and Field Definition Guide."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import struct
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import faiss
import numpy as np
import sqlite_vec

from app.config import settings
from app.schemas.registry import schema_registry

EMBEDDING_DIM = 256


def _pack_f32(vec: np.ndarray) -> bytes:
    """Serialize float32 vector to raw bytes for sqlite-vec."""
    return struct.pack(f"{len(vec)}f", *vec.astype(np.float32).tolist())


def embed_text(text: str, dim: int = EMBEDDING_DIM) -> np.ndarray:
    """
    Compute a deterministic normalized dense embedding over word + char-3gram features.
    Works completely offline without downloading external embedding models.
    """
    vec = np.zeros(dim, dtype=np.float32)
    cleaned = re.sub(r"\s+", " ", (text or "").lower()).strip()
    if not cleaned:
        vec[0] = 1.0
        return vec

    tokens = re.findall(r"[a-z0-9_]+", cleaned)
    features: List[str] = list(tokens)
    for tok in tokens:
        if len(tok) >= 3:
            features.extend(tok[i : i + 3] for i in range(len(tok) - 2))

    for feat in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[idx] += sign

    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec /= norm
    else:
        vec[0] = 1.0
    return vec


class VectorExampleStore:
    """
    Maintains vector indexes over:
    1. Field Definition Guide (per-doc-type field semantics & validation hints)
    2. Human-corrected extraction pairs (raw_document_context, corrected_json)

    Uses sqlite-vec as the primary persistent vector backend and keeps an in-memory
    FAISS IndexFlatIP mirror when backend='faiss' (or for fast similarity scoring).
    """

    def __init__(self, db_path: Path | str | None = None, backend: str | None = None) -> None:
        self.db_path = Path(db_path or settings.doc_intel_db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.backend = backend or settings.doc_intel_vector_backend
        self._init_db()
        self.sync_field_definition_guide()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.enable_load_extension(True)
        sqlite_vec.load(conn)
        conn.enable_load_extension(False)
        return conn

    def _init_db(self) -> None:
        conn = self._connect()
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS rag_items (
                    id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    doc_type TEXT NOT NULL,
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    metadata_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                f"""
                CREATE VIRTUAL TABLE IF NOT EXISTS vec_rag_items USING vec0(
                    item_id TEXT PRIMARY KEY,
                    embedding float[{EMBEDDING_DIM}]
                )
                """
            )
            conn.commit()
        finally:
            conn.close()

    def upsert_item(
        self,
        item_id: str,
        kind: str,
        doc_type: str,
        title: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Insert or update a RAG item and its embedding vector."""
        vec = embed_text(f"{doc_type} {title} {content}")
        packed = _pack_f32(vec)
        meta_str = json.dumps(metadata or {}, default=str)

        conn = self._connect()
        try:
            conn.execute(
                """
                INSERT INTO rag_items (id, kind, doc_type, title, content, metadata_json)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    kind=excluded.kind,
                    doc_type=excluded.doc_type,
                    title=excluded.title,
                    content=excluded.content,
                    metadata_json=excluded.metadata_json
                """,
                (item_id, kind, doc_type, title, content, meta_str),
            )
            conn.execute("DELETE FROM vec_rag_items WHERE item_id = ?", (item_id,))
            conn.execute(
                "INSERT INTO vec_rag_items (item_id, embedding) VALUES (?, ?)",
                (item_id, packed),
            )
            conn.commit()
        finally:
            conn.close()

    def sync_field_definition_guide(self) -> int:
        """Index the Field Definition Guide for every registered document schema."""
        count = 0
        for doc_type in schema_registry.list_types():
            schema_cls = schema_registry.get(doc_type)
            guide = schema_cls.get_field_guide()
            for field_name, definition in guide.items():
                item_id = f"guide::{doc_type}::{field_name}"
                self.upsert_item(
                    item_id=item_id,
                    kind="field_guide",
                    doc_type=doc_type,
                    title=field_name,
                    content=f"{field_name}: {definition}",
                    metadata={"field": field_name, "definition": definition},
                )
                count += 1
        return count

    def add_corrected_example(
        self,
        doc_type: str,
        raw_document_context: str,
        corrected_json: Dict[str, Any],
        example_id: Optional[str] = None,
    ) -> str:
        """Store a human-approved (raw_document_context, corrected_json) pair in the vector index."""
        eid = example_id or f"example::{doc_type}::{uuid.uuid4()}"
        trimmed_context = raw_document_context[:4000]
        self.upsert_item(
            item_id=eid,
            kind="example",
            doc_type=doc_type,
            title=f"Approved {doc_type} example",
            content=trimmed_context,
            metadata={"corrected_json": corrected_json},
        )
        return eid

    def search(
        self,
        query_text: str,
        doc_type: Optional[str] = None,
        kind: Optional[str] = None,
        top_k: int = 3,
    ) -> List[Dict[str, Any]]:
        """Retrieve top-k matching items using sqlite-vec or FAISS."""
        q_vec = embed_text(query_text)
        conn = self._connect()
        try:
            if self.backend == "faiss":
                sql = "SELECT id, kind, doc_type, title, content, metadata_json FROM rag_items WHERE 1=1"
                params: List[Any] = []
                if doc_type:
                    sql += " AND doc_type = ?"
                    params.append(doc_type)
                if kind:
                    sql += " AND kind = ?"
                    params.append(kind)
                rows = conn.execute(sql, params).fetchall()
                if not rows:
                    return []
                matrix = np.vstack([embed_text(f"{r['doc_type']} {r['title']} {r['content']}") for r in rows]).astype(
                    np.float32
                )
                index = faiss.IndexFlatIP(EMBEDDING_DIM)
                index.add(matrix)
                scores, indices = index.search(q_vec.reshape(1, -1), min(top_k, len(rows)))
                results: List[Dict[str, Any]] = []
                for score, idx in zip(scores[0], indices[0]):
                    if idx < 0:
                        continue
                    r = rows[int(idx)]
                    results.append(
                        {
                            "id": r["id"],
                            "kind": r["kind"],
                            "doc_type": r["doc_type"],
                            "title": r["title"],
                            "content": r["content"],
                            "metadata": json.loads(r["metadata_json"]),
                            "score": float(score),
                        }
                    )
                return results

            # Primary sqlite-vec KNN query
            packed_q = _pack_f32(q_vec)
            fetch_k = max(top_k * 8, 25)
            rows = conn.execute(
                """
                SELECT r.id, r.kind, r.doc_type, r.title, r.content, r.metadata_json, v.distance
                FROM vec_rag_items v
                JOIN rag_items r ON r.id = v.item_id
                WHERE v.embedding MATCH ? AND k = ?
                ORDER BY v.distance ASC
                """,
                (packed_q, fetch_k),
            ).fetchall()

            filtered: List[Dict[str, Any]] = []
            for r in rows:
                if doc_type and r["doc_type"] != doc_type:
                    continue
                if kind and r["kind"] != kind:
                    continue
                filtered.append(
                    {
                        "id": r["id"],
                        "kind": r["kind"],
                        "doc_type": r["doc_type"],
                        "title": r["title"],
                        "content": r["content"],
                        "metadata": json.loads(r["metadata_json"]),
                        "score": round(1.0 / (1.0 + float(r["distance"])), 4),
                    }
                )
                if len(filtered) >= top_k:
                    break
            return filtered
        finally:
            conn.close()

    def retrieve_extraction_context(
        self, doc_type: str, document_text: str, top_k_examples: int = 3, top_k_guides: int = 8
    ) -> Dict[str, Any]:
        """Retrieve relevant few-shot human examples and Field Definition Guide entries."""
        examples = self.search(document_text, doc_type=doc_type, kind="example", top_k=top_k_examples)
        guides = self.search(document_text, doc_type=doc_type, kind="field_guide", top_k=top_k_guides)
        return {
            "examples": [
                {
                    "context_snippet": ex["content"][:800],
                    "corrected_json": ex["metadata"].get("corrected_json", {}),
                    "score": ex["score"],
                }
                for ex in examples
            ],
            "field_definitions": [
                {"field": g["title"], "definition": g["metadata"].get("definition", g["content"])}
                for g in guides
            ],
        }
