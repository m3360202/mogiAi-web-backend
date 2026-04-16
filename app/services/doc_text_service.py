"""
Document text extraction service (PDF/DOCX/TXT).
"""
from __future__ import annotations

from io import BytesIO
from typing import Optional

try:  # pragma: no cover - optional dependency
    import PyPDF2
except Exception:  # pragma: no cover
    PyPDF2 = None  # type: ignore

try:  # pragma: no cover - optional dependency
    import docx  # type: ignore
except Exception:  # pragma: no cover
    docx = None  # type: ignore


class DocumentTextService:
    def extract_text(self, file_bytes: bytes, filename: Optional[str] = None, content_type: Optional[str] = None) -> str:
        name = (filename or "").lower()
        ctype = (content_type or "").lower()

        if name.endswith(".pdf") or "pdf" in ctype:
            return self._extract_pdf(file_bytes)
        if name.endswith(".docx") or "docx" in ctype or "word" in ctype:
            return self._extract_docx(file_bytes)
        if name.endswith(".txt") or "text/plain" in ctype:
            return self._extract_txt(file_bytes)

        # Fallback to plain text decode (best-effort)
        return self._extract_txt(file_bytes)

    def normalize(self, text: str, max_chars: int = 8000) -> str:
        cleaned = " ".join(text.replace("\u0000", " ").split())
        return cleaned[:max_chars]

    def _extract_pdf(self, file_bytes: bytes) -> str:
        if not PyPDF2:
            return ""
        try:
            reader = PyPDF2.PdfReader(BytesIO(file_bytes))
            pages = []
            for page in reader.pages:
                pages.append(page.extract_text() or "")
            return "\n".join(pages)
        except Exception:
            return ""

    def _extract_docx(self, file_bytes: bytes) -> str:
        if not docx:
            return ""
        try:
            document = docx.Document(BytesIO(file_bytes))
            return "\n".join([p.text for p in document.paragraphs if p.text])
        except Exception:
            return ""

    def _extract_txt(self, file_bytes: bytes) -> str:
        try:
            return file_bytes.decode("utf-8", errors="ignore")
        except Exception:
            return ""


doc_text_service = DocumentTextService()
