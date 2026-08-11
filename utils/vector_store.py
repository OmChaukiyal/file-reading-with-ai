"""
Vector Store module for managing ChromaDB operations.

This module provides the VectorStore class to initialize, query, upsert,
and manage document chunks and their vector embeddings using ChromaDB.
"""

import logging
import os
from typing import Any, Dict, List, Optional

import chromadb
from chromadb.config import Settings

logger = logging.getLogger(__name__)


class VectorStore:
    """
    Manages vector storage and retrieval operations using ChromaDB.
    """

    def __init__(self, persist_directory: str = 'data/chroma_db', collection_name: str = 'documents') -> None:
        """
        Initialize the VectorStore with a persistent ChromaDB client and collection.

        Args:
            persist_directory: Path to the directory where ChromaDB data is persisted.
            collection_name: Name of the vector collection.
        """
        self.persist_directory = persist_directory
        self.collection_name = collection_name

        try:
            # Ensure persistent directory exists
            if not os.path.exists(self.persist_directory):
                os.makedirs(self.persist_directory, exist_ok=True)
                logger.info(f"Created persist directory at '{self.persist_directory}'.")

            # Initialize ChromaDB PersistentClient
            self.client = chromadb.PersistentClient(
                path=self.persist_directory,
                settings=Settings(anonymized_telemetry=False)
            )

            # Get or create the specified collection.
            # Use cosine distance: with Chroma's default (L2), 1 - distance is
            # meaningless for the app's relevance threshold.
            collection_metadata = {"hnsw:space": "cosine"}
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata=collection_metadata,
            )
            current_space = (self.collection.metadata or {}).get("hnsw:space")
            if current_space != "cosine":
                logger.warning(
                    "Existing collection uses '%s' distance; recreating with cosine.",
                    current_space,
                )
                self.client.delete_collection(name=self.collection_name)
                self.collection = self.client.get_or_create_collection(
                    name=self.collection_name,
                    metadata=collection_metadata,
                )
            logger.info(f"Initialized VectorStore with collection '{self.collection_name}' at '{self.persist_directory}'.")

        except Exception as e:
            logger.error(f"Error initializing VectorStore: {e}", exc_info=True)
            raise

    def add_documents(
        self,
        chunk_ids: List[str],
        texts: List[str],
        embeddings: List[List[float]],
        metadatas: List[Dict[str, Any]]
    ) -> int:
        """
        Add or update documents in the collection using batch processing (upsert).

        Args:
            chunk_ids: List of unique document chunk IDs.
            texts: List of document text strings.
            embeddings: List of vector embeddings corresponding to the texts.
            metadatas: List of metadata dictionaries corresponding to each chunk.

        Returns:
            int: Number of documents successfully added/upserted.
        """
        if not chunk_ids:
            logger.warning("add_documents called with empty document list.")
            return 0

        if not (len(chunk_ids) == len(texts) == len(embeddings) == len(metadatas)):
            error_msg = f"Length mismatch: chunk_ids ({len(chunk_ids)}), texts ({len(texts)}), embeddings ({len(embeddings)}), metadatas ({len(metadatas)})"
            logger.error(error_msg)
            raise ValueError(error_msg)

        batch_size = 100
        total_added = 0
        total_items = len(chunk_ids)

        try:
            for i in range(0, total_items, batch_size):
                end_idx = min(i + batch_size, total_items)
                batch_ids = chunk_ids[i:end_idx]
                batch_texts = texts[i:end_idx]
                batch_embeddings = embeddings[i:end_idx]
                batch_metadatas = metadatas[i:end_idx]

                self.collection.upsert(
                    ids=batch_ids,
                    documents=batch_texts,
                    embeddings=batch_embeddings,
                    metadatas=batch_metadatas
                )

                batch_count = len(batch_ids)
                total_added += batch_count
                logger.debug(f"Upserted batch of {batch_count} items ({total_added}/{total_items}).")

            logger.info(f"Successfully added/upserted {total_added} documents into '{self.collection_name}'.")
            return total_added

        except Exception as e:
            logger.error(f"Error adding documents to collection '{self.collection_name}': {e}", exc_info=True)
            raise

    def query(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        where_filter: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Query the collection for nearest neighbor documents matching a query embedding.

        Args:
            query_embedding: Vector embedding of the query string.
            top_k: Number of nearest matching documents to retrieve.
            where_filter: Optional metadata filtering dictionary (passed to ChromaDB query where param).

        Returns:
            Dict[str, Any]: Dictionary containing keys 'documents', 'metadatas', 'distances', 'ids'.
        """
        empty_result = {
            'documents': [],
            'metadatas': [],
            'distances': [],
            'ids': []
        }

        try:
            if self.collection.count() == 0:
                logger.info("Query called on an empty collection.")
                return empty_result

            query_kwargs: Dict[str, Any] = {
                'query_embeddings': [query_embedding],
                'n_results': top_k
            }
            if where_filter:
                query_kwargs['where'] = where_filter

            results = self.collection.query(**query_kwargs)

            # ChromaDB returns lists of lists for query_embeddings.
            # Extract first list element for single query embedding.
            documents = results.get('documents', [[]])[0] if results.get('documents') else []
            metadatas = results.get('metadatas', [[]])[0] if results.get('metadatas') else []
            distances = results.get('distances', [[]])[0] if results.get('distances') else []
            ids = results.get('ids', [[]])[0] if results.get('ids') else []

            return {
                'documents': documents,
                'metadatas': metadatas,
                'distances': distances,
                'ids': ids
            }

        except Exception as e:
            logger.error(f"Error querying collection '{self.collection_name}': {e}", exc_info=True)
            return empty_result

    def get_collection_stats(self) -> Dict[str, Any]:
        """
        Retrieve statistics for the current collection.

        Returns:
            Dict[str, Any]: Dict containing 'total_documents' (int) and
                           'sources' (list of unique source filenames from metadata).
        """
        try:
            count = self.collection.count()
            if count == 0:
                return {
                    'total_documents': 0,
                    'sources': []
                }

            data = self.collection.get(include=['metadatas'])
            metadatas = data.get('metadatas') or []

            unique_sources = set()
            for meta in metadatas:
                if meta and isinstance(meta, dict):
                    source = meta.get('source') or meta.get('source_file') or meta.get('filename')
                    if source:
                        unique_sources.add(source)

            return {
                'total_documents': count,
                'sources': sorted(list(unique_sources))
            }

        except Exception as e:
            logger.error(f"Error getting collection stats for '{self.collection_name}': {e}", exc_info=True)
            return {
                'total_documents': 0,
                'sources': []
            }

    def delete_source(self, source_name: str) -> None:
        """
        Delete all document chunks associated with a specific source file.

        Args:
            source_name: Name of the source file to delete.
        """
        try:
            self.collection.delete(where={'source': source_name})
            logger.info(f"Deleted all chunks for source '{source_name}' from '{self.collection_name}'.")
        except Exception as e:
            logger.error(f"Error deleting source '{source_name}' from '{self.collection_name}': {e}", exc_info=True)
            raise

    def clear_collection(self) -> None:
        """
        Purge all data by deleting and recreating the collection.
        """
        try:
            self.client.delete_collection(name=self.collection_name)
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            logger.info(f"Cleared and recreated collection '{self.collection_name}'.")
        except Exception as e:
            logger.error(f"Error clearing collection '{self.collection_name}': {e}", exc_info=True)
            raise

    def collection_exists(self) -> bool:
        """
        Check if the collection exists and contains at least one document.

        Returns:
            bool: True if total documents > 0, False otherwise.
        """
        try:
            return self.collection.count() > 0
        except Exception as e:
            logger.error(f"Error checking if collection exists: {e}", exc_info=True)
            return False
