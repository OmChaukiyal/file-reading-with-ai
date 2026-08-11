"""
utils/chunker.py

This module provides functionality to split documents into overlapping text chunks 
for embedding and storage in vector databases such as ChromaDB.
"""

import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from langchain_text_splitters import RecursiveCharacterTextSplitter

try:
    from utils.document_loader import Document
except ImportError:
    @dataclass
    class Document:  # type: ignore[no-redef]
        """Fallback Document representation if utils.document_loader is not available."""
        text: str
        metadata: dict = field(default_factory=dict)

# Module logger
logger = logging.getLogger(__name__)


@dataclass
class Chunk:
    """Dataclass representing a document text chunk.

    Attributes:
        text (str): The chunk text content.
        metadata (dict): Inherited document metadata plus chunk-specific attributes.
        chunk_id (str): Unique ID for ChromaDB in format: {filename}_page{page}_chunk{index}.
    """
    text: str
    metadata: dict = field(default_factory=dict)
    chunk_id: str = ""


def sanitize_filename(filename: str) -> str:
    """Sanitize a filename for chunk ID generation.

    Replaces spaces with underscores and removes all non-alphanumeric,
    non-underscore, and non-hyphen characters.

    Args:
        filename (str): The input filename or path string.

    Returns:
        str: Sanitized filename string.
    """
    if not filename:
        return "document"

    base_name = os.path.basename(str(filename))
    with_underscores = base_name.replace(" ", "_")
    sanitized = re.sub(r"[^a-zA-Z0-9_\-]", "", with_underscores)
    return sanitized if sanitized else "document"


def chunk_documents(
    documents: List[Document],
    chunk_size: int = 500,
    chunk_overlap: int = 50
) -> List[Chunk]:
    """Splits a list of Document objects into overlapping Chunk objects.

    Args:
        documents (List[Document]): List of Document objects to split.
        chunk_size (int, optional): Maximum chunk size in characters. Defaults to 500.
        chunk_overlap (int, optional): Overlap between adjacent chunks in characters. Defaults to 50.

    Returns:
        List[Chunk]: List of generated Chunk objects.
    """
    if not documents:
        logger.warning("No documents passed to chunk_documents.")
        return []

    try:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
    except Exception as e:
        logger.error(f"Failed to instantiate RecursiveCharacterTextSplitter: {e}")
        raise

    chunks: List[Chunk] = []

    for doc_idx, doc in enumerate(documents):
        try:
            # Safely extract text content
            doc_text = ""
            if hasattr(doc, "text") and isinstance(getattr(doc, "text"), str):
                doc_text = getattr(doc, "text")
            elif hasattr(doc, "page_content") and isinstance(getattr(doc, "page_content"), str):
                doc_text = getattr(doc, "page_content")
            elif hasattr(doc, "content") and isinstance(getattr(doc, "content"), str):
                doc_text = getattr(doc, "content")
            elif isinstance(doc, dict):
                doc_text = doc.get("text") or doc.get("page_content") or doc.get("content") or ""

            if not doc_text or not doc_text.strip():
                logger.debug(f"Skipping document at index {doc_idx} because text is empty.")
                continue

            # Safely extract document metadata
            doc_metadata: Dict[str, Any] = {}
            if hasattr(doc, "metadata") and isinstance(doc.metadata, dict):
                doc_metadata = doc.metadata.copy()
            elif isinstance(doc, dict) and isinstance(doc.get("metadata"), dict):
                doc_metadata = doc["metadata"].copy()

            # Determine filename and page for chunk_id generation
            raw_filename = (
                doc_metadata.get("filename")
                or doc_metadata.get("source")
                or doc_metadata.get("file_name")
                or getattr(doc, "filename", f"doc_{doc_idx}")
            )
            sanitized_fn = sanitize_filename(str(raw_filename))

            page = (
                doc_metadata.get("page")
                if doc_metadata.get("page") is not None
                else doc_metadata.get("page_number")
                if doc_metadata.get("page_number") is not None
                else getattr(doc, "page", 1)
            )

            # Split document into raw text pieces
            raw_chunks = splitter.split_text(doc_text)

            chunk_index = 0
            for text_piece in raw_chunks:
                # Skip chunks that are too short (< 20 chars after strip)
                if len(text_piece.strip()) < 20:
                    continue

                chunk_meta = doc_metadata.copy()
                chunk_meta["chunk_index"] = chunk_index
                # Ensure 'source' key exists for ChromaDB metadata filtering
                if "source" not in chunk_meta:
                    chunk_meta["source"] = chunk_meta.get("filename", str(raw_filename))

                # Generate chunk_id: {filename}_page{page}_chunk{index}
                chunk_id = f"{sanitized_fn}_page{page}_chunk{chunk_index}"

                chunk = Chunk(
                    text=text_piece,
                    metadata=chunk_meta,
                    chunk_id=chunk_id
                )
                chunks.append(chunk)
                chunk_index += 1

        except Exception as e:
            logger.error(f"Error processing document at index {doc_idx}: {e}", exc_info=True)

    logger.info(f"Created {len(chunks)} chunks from {len(documents)} input document(s).")
    return chunks


def get_chunk_stats(chunks: List[Chunk]) -> Dict[str, Any]:
    """Calculates summary statistics for a list of Chunk objects.

    Args:
        chunks (List[Chunk]): List of Chunk objects to analyze.

    Returns:
        Dict[str, Any]: Dictionary containing summary metrics:
            - total_chunks: Total number of chunks
            - avg_chunk_length: Average length of chunk text (float)
            - min_chunk_length: Minimum chunk text length (int)
            - max_chunk_length: Maximum chunk text length (int)
            - unique_sources: Count of unique sources/filenames (int)
    """
    if not chunks:
        return {
            "total_chunks": 0,
            "avg_chunk_length": 0.0,
            "min_chunk_length": 0,
            "max_chunk_length": 0,
            "unique_sources": 0
        }

    try:
        lengths = [len(c.text) for c in chunks]
        total_chunks = len(chunks)
        avg_chunk_length = round(sum(lengths) / total_chunks, 2)
        min_chunk_length = min(lengths)
        max_chunk_length = max(lengths)

        sources = set()
        for c in chunks:
            src = (
                c.metadata.get("filename")
                or c.metadata.get("source")
                or c.metadata.get("file_name")
            )
            if src:
                sources.add(str(src))

        return {
            "total_chunks": total_chunks,
            "avg_chunk_length": avg_chunk_length,
            "min_chunk_length": min_chunk_length,
            "max_chunk_length": max_chunk_length,
            "unique_sources": len(sources)
        }
    except Exception as e:
        logger.error(f"Error calculating chunk stats: {e}", exc_info=True)
        return {
            "total_chunks": len(chunks),
            "avg_chunk_length": 0.0,
            "min_chunk_length": 0,
            "max_chunk_length": 0,
            "unique_sources": 0
        }
