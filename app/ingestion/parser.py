"""M1: Document ingestion, Docling parsing, OCR fallbacks, table extraction, and negative guardrails."""

from __future__ import annotations

import base64
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import docx
import numpy as np
import pypdf
import pypdfium2 as pdfium
from PIL import Image

from app.config import settings

logger = logging.getLogger(__name__)


class DocumentIngestionError(Exception):
    """Base error raised during document validation, parsing, or OCR."""


class UnsupportedFileTypeError(DocumentIngestionError):
    """Raised when an uploaded file extension is not supported."""


class PasswordProtectedPDFError(DocumentIngestionError):
    """Raised when an uploaded PDF is encrypted / password-protected."""


class PageLimitExceededError(DocumentIngestionError):
    """Raised when a PDF exceeds the maximum allowed page count."""


class BlurredScanError(DocumentIngestionError):
    """Raised when an uploaded image is too blurry for reliable OCR."""


@dataclass
class ParsedDocument:
    """Normalized parsing output passed into the LangGraph extraction pipeline."""

    file_path: Path
    filename: str
    file_type: str
    page_count: int
    raw_text: str
    markdown_text: str
    tables: List[Dict[str, Any]] = field(default_factory=list)
    page_images_b64: List[str] = field(default_factory=list)
    parser_backend: str = "docling"
    parse_time_seconds: float = 0.0
    time_per_page_seconds: float = 0.0
    quality_metrics: Dict[str, Any] = field(default_factory=dict)


class DocumentParser:
    """Multi-format parser using Docling (primary), Camelot, RapidOCR/Tesseract, pypdf, and python-docx."""

    def __init__(self) -> None:
        self._docling_converter = None
        self._rapid_ocr = None

    def _get_docling_converter(self):
        """Lazily initialize Docling DocumentConverter with OCR and ACCURATE table structure."""
        if self._docling_converter is not None:
            return self._docling_converter

        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
        from docling.document_converter import DocumentConverter, PdfFormatOption

        pipeline_options = PdfPipelineOptions(
            do_ocr=True,
            do_table_structure=True,
        )
        pipeline_options.table_structure_options.mode = TableFormerMode.ACCURATE

        self._docling_converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options),
            }
        )
        return self._docling_converter

    def _get_rapid_ocr(self):
        """Lazily initialize RapidOCR fallback (bundled with docling dependencies)."""
        if self._rapid_ocr is None:
            from rapidocr import RapidOCR

            self._rapid_ocr = RapidOCR()
        return self._rapid_ocr

    @staticmethod
    def check_image_sharpness(image_path: Path) -> float:
        """Compute Laplacian variance as a sharpness metric for scanned images."""
        img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise DocumentIngestionError(f"Could not decode image file: {image_path.name}")
        return float(cv2.Laplacian(img, cv2.CV_64F).var())

    @staticmethod
    def _encode_image_b64(image_path: Path, max_dim: int = 1600) -> str:
        """Encode an image to base64 PNG for Vision LLM multimodal prompts."""
        with Image.open(image_path) as img:
            rgb = img.convert("RGB")
            rgb.thumbnail((max_dim, max_dim))
            from io import BytesIO

            buf = BytesIO()
            rgb.save(buf, format="PNG")
            return base64.b64encode(buf.getvalue()).decode("ascii")

    @staticmethod
    def _render_pdf_first_page_b64(pdf_path: Path, max_dim: int = 1600) -> Optional[str]:
        """Render the first PDF page via pypdfium2 for Vision LLM context."""
        try:
            pdf = pdfium.PdfDocument(str(pdf_path))
            if len(pdf) == 0:
                return None
            page = pdf[0]
            bitmap = page.render(scale=1.5)
            pil_img = bitmap.to_pil().convert("RGB")
            pil_img.thumbnail((max_dim, max_dim))
            from io import BytesIO

            buf = BytesIO()
            pil_img.save(buf, format="PNG")
            return base64.b64encode(buf.getvalue()).decode("ascii")
        except Exception as exc:
            logger.debug("PDF page render failed: %s", exc)
            return None

    def _inspect_pdf_guardrails(self, pdf_path: Path) -> tuple[int, str]:
        """Check encryption and page count limits; also extract embedded pypdf text."""
        try:
            reader = pypdf.PdfReader(str(pdf_path))
        except Exception as exc:
            raise DocumentIngestionError(f"Corrupted or unreadable PDF '{pdf_path.name}': {exc}") from exc

        if reader.is_encrypted:
            try:
                decrypt_result = reader.decrypt("")
            except Exception:
                decrypt_result = 0
            if decrypt_result == 0:
                raise PasswordProtectedPDFError(
                    f"PDF '{pdf_path.name}' is password-protected and cannot be processed without decryption."
                )

        page_count = len(reader.pages)
        if page_count == 0:
            raise DocumentIngestionError(f"PDF '{pdf_path.name}' contains 0 pages.")
        if page_count > settings.doc_intel_max_pages:
            raise PageLimitExceededError(
                f"PDF '{pdf_path.name}' has {page_count} pages, exceeding the limit of {settings.doc_intel_max_pages} pages."
            )

        pages_text: List[str] = []
        for idx, page in enumerate(reader.pages):
            txt = page.extract_text() or ""
            if txt.strip():
                pages_text.append(f"--- Page {idx + 1} ---\n{txt.strip()}")
        return page_count, "\n\n".join(pages_text)

    def _extract_tables_camelot(self, pdf_path: Path) -> List[Dict[str, Any]]:
        """Fallback table extraction using Camelot for complex PDF tables."""
        if not settings.doc_intel_enable_camelot:
            return []
        try:
            import camelot

            tables_out: List[Dict[str, Any]] = []
            for flavor in ("lattice", "stream"):
                try:
                    tables = camelot.read_pdf(str(pdf_path), pages="1-5", flavor=flavor)
                except Exception:
                    continue
                for idx, tbl in enumerate(tables):
                    df = tbl.df
                    if df.empty:
                        continue
                    headers = [str(c).strip() for c in df.iloc[0].tolist()]
                    rows = [
                        {headers[i] if i < len(headers) and headers[i] else f"col_{i}": str(val).strip() for i, val in enumerate(row)}
                        for row in df.iloc[1:].values.tolist()
                    ]
                    tables_out.append({"table_index": idx, "source": f"camelot_{flavor}", "rows": rows})
                if tables_out:
                    break
            return tables_out
        except Exception as exc:
            logger.debug("Camelot fallback skipped/failed: %s", exc)
            return []

    def _ocr_image_fallback(self, image_path: Path) -> str:
        """OCR fallback using Tesseract (if installed) or RapidOCR."""
        try:
            import pytesseract

            with Image.open(image_path) as img:
                text = pytesseract.image_to_string(img)
                if text and text.strip():
                    return text.strip()
        except Exception as exc:
            logger.debug("Tesseract fallback unavailable: %s", exc)

        try:
            ocr = self._get_rapid_ocr()
            result = ocr(str(image_path))
            # RapidOCR v3 returns RapidOCROutput with .txts attribute or tuple list
            if hasattr(result, "txts") and result.txts:
                return "\n".join(str(t) for t in result.txts if t)
            if isinstance(result, tuple) and result[0]:
                return "\n".join(str(line[1]) for line in result[0] if len(line) > 1)
        except Exception as exc:
            logger.debug("RapidOCR fallback failed: %s", exc)

        return ""

    @staticmethod
    def _parse_docx_fallback(docx_path: Path) -> tuple[str, List[Dict[str, Any]]]:
        """Extract paragraphs and tables from DOCX using python-docx."""
        document = docx.Document(str(docx_path))
        parts: List[str] = [p.text.strip() for p in document.paragraphs if p.text and p.text.strip()]
        tables_out: List[Dict[str, Any]] = []

        for t_idx, table in enumerate(document.tables):
            rows_raw = [[cell.text.strip() for cell in row.cells] for row in table.rows]
            if not rows_raw:
                continue
            headers = rows_raw[0]
            dict_rows = []
            md_lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
            for row in rows_raw[1:]:
                md_lines.append("| " + " | ".join(row) + " |")
                dict_rows.append(
                    {
                        headers[i] if i < len(headers) and headers[i] else f"col_{i}": row[i]
                        for i in range(len(row))
                    }
                )
            tables_out.append({"table_index": t_idx, "source": "python-docx", "rows": dict_rows})
            parts.append("\n".join(md_lines))

        return "\n\n".join(parts), tables_out

    def _run_docling(self, file_path: Path) -> tuple[str, List[Dict[str, Any]], int]:
        """Run Docling DocumentConverter and extract markdown + structured tables."""
        converter = self._get_docling_converter()
        result = converter.convert(str(file_path))
        doc = result.document
        markdown_text = doc.export_to_markdown() if hasattr(doc, "export_to_markdown") else str(doc)
        tables_out: List[Dict[str, Any]] = []
        for idx, table in enumerate(getattr(doc, "tables", []) or []):
            try:
                df = table.export_to_dataframe(doc=doc)
                rows = df.to_dict(orient="records")
                tables_out.append({"table_index": idx, "source": "docling", "rows": rows})
            except Exception as exc:
                logger.debug("Docling table export error: %s", exc)
        pages = getattr(doc, "pages", None)
        page_count = len(pages) if pages else 1
        return markdown_text, tables_out, max(page_count, 1)

    def parse(self, file_path: Path | str, use_docling: Optional[bool] = None) -> ParsedDocument:
        """Validate, parse, OCR, and extract tables from PDF, JPG/PNG, or DOCX."""
        start = time.perf_counter()
        path = Path(file_path)
        if not path.exists():
            raise DocumentIngestionError(f"File not found: {path}")

        ext = path.suffix.lower()
        if ext not in settings.supported_extensions:
            raise UnsupportedFileTypeError(
                f"Unsupported file type '{ext}'. Allowed extensions: {', '.join(settings.supported_extensions)}."
            )

        should_use_docling = settings.doc_intel_enable_docling if use_docling is None else use_docling
        quality_metrics: Dict[str, Any] = {}
        page_images_b64: List[str] = []
        tables: List[Dict[str, Any]] = []
        markdown_text = ""
        page_count = 1
        backend = "docling"

        if ext == ".pdf":
            page_count, pypdf_text = self._inspect_pdf_guardrails(path)
            b64 = self._render_pdf_first_page_b64(path)
            if b64:
                page_images_b64.append(b64)

            # Fast path for huge text-embedded PDFs (e.g., 50-100 pages) to avoid multi-minute CPU OCR
            if page_count >= 50 and len(pypdf_text.strip()) > page_count * 20:
                markdown_text = pypdf_text
                backend = "pypdf_large_pdf"
            elif should_use_docling:
                try:
                    markdown_text, tables, _ = self._run_docling(path)
                    backend = "docling"
                except Exception as exc:
                    logger.warning("Docling PDF parsing failed, falling back to pypdf/Camelot: %s", exc)
                    markdown_text = pypdf_text
                    backend = "pypdf_fallback"
            else:
                markdown_text = pypdf_text
                backend = "pypdf"

            if not markdown_text.strip() and pypdf_text.strip():
                markdown_text = pypdf_text

            if not tables and page_count <= 20:
                tables = self._extract_tables_camelot(path)

        elif ext in {".png", ".jpg", ".jpeg"}:
            sharpness = self.check_image_sharpness(path)
            quality_metrics["laplacian_variance"] = round(sharpness, 2)
            if sharpness < settings.doc_intel_min_image_blur_variance:
                raise BlurredScanError(
                    f"Image '{path.name}' is too blurry for reliable OCR (sharpness={sharpness:.2f} < {settings.doc_intel_min_image_blur_variance})."
                )
            page_images_b64.append(self._encode_image_b64(path))

            if should_use_docling:
                try:
                    markdown_text, tables, _ = self._run_docling(path)
                    backend = "docling_ocr"
                except Exception as exc:
                    logger.warning("Docling image OCR failed, falling back to Tesseract/RapidOCR: %s", exc)
                    markdown_text = self._ocr_image_fallback(path)
                    backend = "ocr_fallback"
            else:
                markdown_text = self._ocr_image_fallback(path)
                backend = "ocr_fallback"

            if not markdown_text.strip():
                markdown_text = self._ocr_image_fallback(path)
                if markdown_text.strip():
                    backend = "ocr_fallback"

        elif ext == ".docx":
            if should_use_docling:
                try:
                    markdown_text, tables, page_count = self._run_docling(path)
                    backend = "docling_docx"
                except Exception as exc:
                    logger.warning("Docling DOCX parsing failed, falling back to python-docx: %s", exc)
                    markdown_text, tables = self._parse_docx_fallback(path)
                    backend = "python_docx_fallback"
            else:
                markdown_text, tables = self._parse_docx_fallback(path)
                backend = "python_docx"

            if not markdown_text.strip():
                markdown_text, tables = self._parse_docx_fallback(path)

        elapsed = round(time.perf_counter() - start, 4)
        per_page = round(elapsed / max(page_count, 1), 4)
        logger.info(
            "Parsed %s (%s, %d pages) via %s in %.3fs (%.3fs/page)",
            path.name,
            ext,
            page_count,
            backend,
            elapsed,
            per_page,
        )

        return ParsedDocument(
            file_path=path,
            filename=path.name,
            file_type=ext.lstrip("."),
            page_count=page_count,
            raw_text=markdown_text,
            markdown_text=markdown_text,
            tables=tables,
            page_images_b64=page_images_b64,
            parser_backend=backend,
            parse_time_seconds=elapsed,
            time_per_page_seconds=per_page,
            quality_metrics=quality_metrics,
        )
