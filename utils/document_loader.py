"""
Document Loader Module for RAG-based Document Q&A App.

This module provides functionality to load and extract text from various document
formats including PDF, TXT, and DOCX files uploaded via Streamlit or standard file-like objects.
"""

from dataclasses import dataclass, field
import io
import logging
import os
from typing import Any, Dict, List

import docx
import fitz  # PyMuPDF

# Configure module logger
logger = logging.getLogger(__name__)


@dataclass
class Document:
    """
    Dataclass representing an extracted document page or text content.

    Attributes:
        text (str): The extracted text content.
        metadata (dict): Source metadata including filename, page_number, and file_type.
    """
    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)


def load_pdf(file: Any) -> List[Document]:
    """
    Extract text page by page from a PDF file using PyMuPDF (fitz).

    Args:
        file: Streamlit UploadedFile or file-like object with .read(), .name, and .seek() methods.

    Returns:
        List[Document]: List of Document objects, one for each non-empty page.
    """
    documents: List[Document] = []
    filename = getattr(file, "name", "unknown.pdf")

    try:
        content_bytes = file.read()
        if hasattr(file, "seek"):
            file.seek(0)

        pdf_doc = fitz.open(stream=content_bytes, filetype="pdf")

        for page_num, page in enumerate(pdf_doc, start=1):
            text = page.get_text()

            # Skip pages with empty or whitespace-only text
            if not text or not text.strip():
                continue

            metadata = {
                "filename": filename,
                "page_number": page_num,
                "file_type": "pdf",
            }
            documents.append(Document(text=text.strip(), metadata=metadata))

        pdf_doc.close()
        logger.info(
            "Successfully extracted %d pages from PDF '%s'.",
            len(documents),
            filename,
        )

    except Exception as e:
        logger.error("Error reading PDF file '%s': %s", filename, str(e), exc_info=True)
        raise

    return documents


def load_txt(file: Any) -> List[Document]:
    """
    Read full text from a TXT file. Tries UTF-8 encoding first, falling back to latin-1.

    Args:
        file: Streamlit UploadedFile or file-like object with .read(), .name, and .seek() methods.

    Returns:
        List[Document]: A list containing a single Document object with full text.
    """
    filename = getattr(file, "name", "unknown.txt")

    try:
        content_bytes = file.read()
        if hasattr(file, "seek"):
            file.seek(0)

        if isinstance(content_bytes, bytes):
            try:
                text = content_bytes.decode("utf-8")
            except UnicodeDecodeError:
                logger.warning(
                    "UTF-8 decoding failed for '%s'. Falling back to latin-1.",
                    filename,
                )
                text = content_bytes.decode("latin-1")
        else:
            text = str(content_bytes)

        metadata = {
            "filename": filename,
            "page_number": 1,
            "file_type": "txt",
        }
        logger.info("Successfully loaded TXT file '%s'.", filename)
        return [Document(text=text, metadata=metadata)]

    except Exception as e:
        logger.error("Error reading TXT file '%s': %s", filename, str(e), exc_info=True)
        raise


def load_docx(file: Any) -> List[Document]:
    """
    Extract paragraphs from a DOCX file using python-docx and combine non-empty paragraphs into text.

    Args:
        file: Streamlit UploadedFile or file-like object with .read(), .name, and .seek() methods.

    Returns:
        List[Document]: A list containing a single Document with combined paragraph text.
    """
    filename = getattr(file, "name", "unknown.docx")

    try:
        content_bytes = file.read()
        if hasattr(file, "seek"):
            file.seek(0)

        stream = io.BytesIO(content_bytes) if isinstance(content_bytes, bytes) else file
        docx_doc = docx.Document(stream)

        paragraphs = [
            p.text.strip() for p in docx_doc.paragraphs if p.text and p.text.strip()
        ]
        combined_text = "\n".join(paragraphs)

        metadata = {
            "filename": filename,
            "page_number": 1,
            "file_type": "docx",
        }
        logger.info("Successfully loaded DOCX file '%s'.", filename)
        return [Document(text=combined_text, metadata=metadata)]

    except Exception as e:
        logger.error("Error reading DOCX file '%s': %s", filename, str(e), exc_info=True)
        raise


def load_document(file: Any) -> List[Document]:
    """
    Dispatcher function to detect file type from extension and call appropriate loader.

    Args:
        file: Streamlit UploadedFile or file-like object with .name attribute.

    Returns:
        List[Document]: Extracted Document objects.

    Raises:
        ValueError: If file type is unsupported.
    """
    filename = getattr(file, "name", "")
    _, ext = os.path.splitext(filename)
    ext_lower = ext.lower()

    if ext_lower == ".pdf":
        return load_pdf(file)
    elif ext_lower == ".txt":
        return load_txt(file)
    elif ext_lower == ".docx":
        return load_docx(file)
    else:
        raise ValueError(
            f"Unsupported file type: '{ext}'. Supported file types are .pdf, .txt, .docx"
        )
