"""PDF parsing utilities based on PyMuPDF.

The MVP intentionally avoids OCR. If a PDF is scanned and contains almost no
machine-readable text, the parser raises a clear error instead of silently
feeding empty content to the LLM.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import fitz  # PyMuPDF

from .exceptions import PDFExtractionError
from .models import PageText

_MIN_TOTAL_TEXT_CHARS = 500


def compute_sha256(data: bytes) -> str:
    """Return a stable paper hash used for caching and output folder naming."""
    return hashlib.sha256(data).hexdigest()[:24]


def clean_extracted_text(text: str) -> str:
    """Normalize spacing while preserving paragraph-like boundaries."""
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pages_from_pdf(pdf_path: str | Path) -> list[PageText]:
    """Extract text from each page of a PDF.

    Raises:
        PDFExtractionError: If the file cannot be opened, is encrypted, or has
        insufficient text for a non-OCR pipeline.
    """
    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise PDFExtractionError(f"PDF file not found: {pdf_path}")

    try:
        document = fitz.open(pdf_path)
    except Exception as exc:  # PyMuPDF raises different exception types by file condition.
        raise PDFExtractionError(f"Unable to open PDF. Detail: {exc}") from exc

    try:
        if document.is_encrypted:
            raise PDFExtractionError("The PDF is encrypted/password-protected. Please upload an unlocked PDF.")

        if document.page_count == 0:
            raise PDFExtractionError("The PDF has no pages.")

        pages: list[PageText] = []
        for page_index in range(document.page_count):
            try:
                page = document.load_page(page_index)
                # sort=True usually improves reading order for scholarly PDFs.
                text = page.get_text("text", sort=True)
                pages.append(PageText(page=page_index + 1, text=clean_extracted_text(text)))
            except Exception as exc:
                raise PDFExtractionError(f"Failed to extract text from page {page_index + 1}. Detail: {exc}") from exc

        total_chars = sum(len(page.text) for page in pages)
        if total_chars < _MIN_TOTAL_TEXT_CHARS:
            raise PDFExtractionError(
                "The PDF contains very little extractable text. It may be scanned or image-based. "
                "This MVP does not use OCR yet. Please try a text-based PDF."
            )

        return pages
    finally:
        document.close()
