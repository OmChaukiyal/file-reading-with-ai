"""Embedding Utility Module for RAG-based Document Q&A App.

This module handles text embedding using sentence-transformers with caching support via Streamlit.
"""

import logging
from typing import List, Union

import streamlit as st
from sentence_transformers import SentenceTransformer

# Configure module logger
logger = logging.getLogger(__name__)


@st.cache_resource
def get_embedding_model(model_name: str = 'all-MiniLM-L6-v2') -> SentenceTransformer:
    """Load and cache the embedding model.

    Args:
        model_name (str): The name or path of the sentence-transformer model.

    Returns:
        SentenceTransformer: Loaded sentence transformer model instance.
    """
    logger.info("Loading sentence-transformer model: %s", model_name)
    try:
        model = SentenceTransformer(model_name)
        logger.info("Successfully loaded sentence-transformer model: %s", model_name)
        return model
    except Exception as e:
        logger.error("Failed to load sentence-transformer model '%s': %s", model_name, str(e))
        raise


class EmbeddingEngine:
    """Engine for generating vector embeddings using sentence-transformers."""

    def __init__(self, model_name: str = 'all-MiniLM-L6-v2') -> None:
        """Initialize the EmbeddingEngine with a specified model name.

        Args:
            model_name (str): Name of the sentence-transformer model. Defaults to 'all-MiniLM-L6-v2'.
        """
        self.model_name = model_name
        try:
            self.model = get_embedding_model(self.model_name)
            logger.info("EmbeddingEngine successfully initialized with model: %s", self.model_name)
        except Exception as e:
            logger.error("Failed to initialize EmbeddingEngine with model '%s': %s", self.model_name, str(e))
            raise

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts into vector representations.

        Args:
            texts (list[str]): A list of text strings to be embedded.

        Returns:
            list[list[float]]: List of embedding vectors as Python float lists.
        """
        if not texts:
            logger.warning("Empty text list provided to embed_texts. Returning empty list.")
            return []

        try:
            embeddings = self.model.encode(texts)
            if hasattr(embeddings, "tolist"):
                return embeddings.tolist()
            return [list(map(float, emb)) for emb in embeddings]
        except Exception as e:
            logger.error("Error generating text embeddings for batch of size %d: %s", len(texts), str(e))
            raise

    def embed_query(self, query: str) -> list[float]:
        """Embed a single query string into a vector representation.

        Args:
            query (str): The search query or text string to embed.

        Returns:
            list[float]: Embedding vector as a Python float list.
        """
        try:
            embedding = self.model.encode(query)
            if hasattr(embedding, "tolist"):
                return embedding.tolist()
            return [float(val) for val in embedding]
        except Exception as e:
            logger.error("Error generating query embedding: %s", str(e))
            raise

    def get_dimension(self) -> int:
        """Get the embedding vector dimension for the active model.

        Returns:
            int: Dimension size of the embedding vector (e.g. 384 for all-MiniLM-L6-v2).
        """
        try:
            dimension = self.model.get_sentence_embedding_dimension()
            if dimension is None:
                raise ValueError("Embedding dimension returned None.")
            return int(dimension)
        except Exception as e:
            logger.error("Error getting embedding dimension for model '%s': %s", self.model_name, str(e))
            raise
