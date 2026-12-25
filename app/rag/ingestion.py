"""Document ingestion pipeline for medical literature, guidelines, and EHR narratives.

Architectural Mechanics:
- Document Format Support: .txt, .md, .json, and .pdf documents.
- Validation: Size restriction (default 10MB), empty file checks, non-printable character scrubbing.
- Deduplication: SHA256 document content hashing prevents redundant chunk embeddings.
- Metadata Provenance: Captures file source, page numbers, ingest timestamp, and stable IDs.
- Deterministic IDs: Generates stable document IDs and chunk IDs.
"""

import hashlib
import json
import time
from pathlib import Path
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field

from app.rag.chunking import MedicalChunker, TextChunk
from app.utils.config import settings
from app.utils.logger import get_logger

logger = get_logger("Ingestion")


class IngestionSummary(BaseModel):
    """Pydantic schema reporting ingestion pipeline diagnostics."""

    document_id: str
    source_filename: str
    total_characters: int
    chunks_created: int
    duplicate: bool = False
    ocr_used: bool = False
    pages_extracted: int = 1
    duration_ms: float
    chunk_ids: List[str] = Field(default_factory=list)
    status: str = "success"
    error: Optional[str] = None


class DocumentIngestionError(Exception):
    """Base exception for document ingestion failures."""

    pass


class DocumentIngestor:
    """Production-grade document validation, extraction, chunking, and indexing engine."""

    SUPPORTED_EXTENSIONS = {".txt", ".md", ".json", ".pdf"}

    def __init__(
        self,
        chunker: Optional[MedicalChunker] = None,
        max_file_size_bytes: int = settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024,
        allowed_base_dirs: Optional[List[Path]] = None,
    ):
        self.chunker = chunker or MedicalChunker()
        self.max_file_size_bytes = max_file_size_bytes
        self.allowed_base_dirs = (
            [Path(d).resolve() for d in allowed_base_dirs] if allowed_base_dirs else None
        )
        self._ingested_hashes: Dict[str, str] = {}  # hash -> document_id

    _BLOCKED_FILENAMES = {".env", ".env.local", "id_rsa", "id_ed25519"}

    def _validate_path_safety(self, file_path: Path) -> Path:
        """Validates against null bytes, sensitive filenames, and directory traversal."""
        raw_str = str(file_path)
        if "\x00" in raw_str:
            raise DocumentIngestionError("Invalid file path containing null byte.")

        resolved = file_path.resolve()
        if resolved.name.lower() in self._BLOCKED_FILENAMES or resolved.name.lower().startswith(
            ".env."
        ):
            if resolved.name.lower() != ".env.example":
                raise DocumentIngestionError(
                    f"Access to protected configuration file '{resolved.name}' is forbidden."
                )

        if self.allowed_base_dirs is not None:
            if not any(
                resolved == base or resolved.is_relative_to(base) for base in self.allowed_base_dirs
            ):
                raise DocumentIngestionError(
                    f"Path traversal rejected: '{file_path.name}' is outside allowed directories."
                )

        return resolved

    def extract_text(self, file_path: Path) -> List[tuple]:
        """Extract text content and page numbers from supported file types.

        Returns:
            List of (page_number: int, page_text: str) tuples.
        """
        file_path = self._validate_path_safety(Path(file_path))
        if not file_path.exists():
            raise DocumentIngestionError(f"File not found: {file_path.name}")
        if not file_path.is_file():
            raise DocumentIngestionError(f"Path is not a regular file: {file_path.name}")

        file_size = file_path.stat().st_size
        if file_size == 0:
            raise DocumentIngestionError(f"Document is empty (0 bytes): {file_path.name}")
        if file_size > self.max_file_size_bytes:
            raise DocumentIngestionError(
                f"File size {file_size} bytes exceeds maximum allowed limit {self.max_file_size_bytes} bytes."
            )

        suffix = file_path.suffix.lower()
        if suffix not in self.SUPPORTED_EXTENSIONS:
            raise DocumentIngestionError(
                f"Unsupported file format '{suffix}'. Allowed: {sorted(list(self.SUPPORTED_EXTENSIONS))}"
            )

        pages: List[tuple] = []

        if suffix in {".txt", ".md"}:
            with open(file_path, "r", encoding="utf-8", errors="replace") as f:
                text = f.read()
            pages.append((1, text))

        elif suffix == ".json":
            with open(file_path, "r", encoding="utf-8", errors="replace") as f:
                data = json.load(f)
            # Normalize JSON into structured clinical text
            text = json.dumps(data, indent=2)
            pages.append((1, text))

        elif suffix == ".pdf":
            try:
                import pypdf

                reader = pypdf.PdfReader(str(file_path))
                if reader.is_encrypted:
                    raise DocumentIngestionError(
                        f"Encrypted PDF '{file_path.name}' cannot be processed. Upload an unlocked PDF."
                    )

                for page_num, page in enumerate(reader.pages, start=1):
                    extracted = page.extract_text() or ""
                    if extracted.strip():
                        pages.append((page_num, extracted))

                # Scanned PDF OCR fallback via pytesseract + embedded PDF images when no text layer exists
                if not pages:
                    ocr_pages = self._extract_pdf_with_ocr(reader, file_path.name)
                    if ocr_pages:
                        pages.extend(ocr_pages)
                        self._last_ocr_used = True
                    else:
                        raise DocumentIngestionError(
                            f"No extractable text or OCR-readable images found in PDF: {file_path.name}"
                        )
            except DocumentIngestionError:
                raise
            except Exception as e:
                logger.error(f"Failed to parse PDF {file_path.name}: {e.__class__.__name__}")
                raise DocumentIngestionError(
                    f"Malformed or unreadable PDF '{file_path.name}'."
                ) from e

        return pages

    def _extract_pdf_with_ocr(self, reader: Any, filename: str) -> List[tuple]:
        """Attempts OCR over embedded images in scanned PDF pages using pytesseract + Pillow."""
        try:
            import io
            from PIL import Image
            import pytesseract
        except ImportError:
            logger.info("pytesseract/Pillow unavailable; skipping OCR fallback.")
            return []

        ocr_pages: List[tuple] = []
        for page_num, page in enumerate(reader.pages, start=1):
            images = getattr(page, "images", None) or []
            page_texts: List[str] = []
            for img_file in images:
                try:
                    raw = img_file.data
                    with Image.open(io.BytesIO(raw)) as pil_img:
                        txt = pytesseract.image_to_string(pil_img) or ""
                        if txt.strip():
                            page_texts.append(txt.strip())
                except Exception as exc:
                    logger.warning(
                        f"OCR skipped image on page {page_num} of {filename}: {exc.__class__.__name__}"
                    )
            if page_texts:
                ocr_pages.append((page_num, "\n".join(page_texts)))
        return ocr_pages

    def process_file(
        self,
        file_path: Path,
        custom_document_id: Optional[str] = None,
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> tuple[IngestionSummary, List[TextChunk]]:
        """Validate, extract, deduplicate, and chunk a document.

        Returns:
            (IngestionSummary, List[TextChunk])
        """
        start_time = time.time()
        file_path = Path(file_path)
        self._last_ocr_used = False

        pages = self.extract_text(file_path)
        ocr_used = bool(self._last_ocr_used)
        combined_text = "\n\n".join(text for _, text in pages)
        doc_hash = hashlib.sha256(combined_text.encode("utf-8")).hexdigest()

        # Check duplicate
        if doc_hash in self._ingested_hashes:
            existing_doc_id = self._ingested_hashes[doc_hash]
            duration = (time.time() - start_time) * 1000
            logger.info(
                f"Duplicate document detected ({file_path.name}); maps to {existing_doc_id}"
            )
            summary = IngestionSummary(
                document_id=existing_doc_id,
                source_filename=file_path.name,
                total_characters=len(combined_text),
                chunks_created=0,
                duplicate=True,
                ocr_used=ocr_used,
                pages_extracted=len(pages),
                duration_ms=round(duration, 2),
                status="duplicate_skipped",
            )
            return summary, []

        doc_id = custom_document_id or f"doc_{doc_hash[:10]}"
        self._ingested_hashes[doc_hash] = doc_id

        all_chunks: List[TextChunk] = []
        for page_num, page_text in pages:
            page_chunks = self.chunker.chunk_document(
                document_id=doc_id,
                text=page_text,
                source=file_path.name,
                page_number=page_num,
                extra_metadata=extra_metadata,
            )
            all_chunks.extend(page_chunks)

        duration = (time.time() - start_time) * 1000
        summary = IngestionSummary(
            document_id=doc_id,
            source_filename=file_path.name,
            total_characters=len(combined_text),
            chunks_created=len(all_chunks),
            duplicate=False,
            ocr_used=ocr_used,
            pages_extracted=len(pages),
            duration_ms=round(duration, 2),
            chunk_ids=[c.chunk_id for c in all_chunks],
            status="success",
        )

        logger.info(
            f"Successfully ingested {file_path.name}: {len(all_chunks)} chunks created in {duration:.2f}ms."
        )
        return summary, all_chunks

    def process_raw_text(
        self,
        text: str,
        source_name: str = "raw_input",
        document_id: Optional[str] = None,
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> tuple[IngestionSummary, List[TextChunk]]:
        """Ingest raw in-memory clinical text strings."""
        start_time = time.time()
        if not text.strip():
            raise DocumentIngestionError("Cannot ingest empty raw text.")

        doc_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        doc_id = document_id or f"doc_{doc_hash[:10]}"

        chunks = self.chunker.chunk_document(
            document_id=doc_id,
            text=text,
            source=source_name,
            page_number=1,
            extra_metadata=extra_metadata,
        )

        duration = (time.time() - start_time) * 1000
        summary = IngestionSummary(
            document_id=doc_id,
            source_filename=source_name,
            total_characters=len(text),
            chunks_created=len(chunks),
            duplicate=False,
            duration_ms=round(duration, 2),
            chunk_ids=[c.chunk_id for c in chunks],
            status="success",
        )
        return summary, chunks
