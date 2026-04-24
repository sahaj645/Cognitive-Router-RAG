"""Embedding functions for semantic similarity computation.

Supports pluggable embedders (OpenAI, Ollama, or deterministic hash-based fallback).
"""

import logging
from typing import List

import numpy as np

from app.config import EMBEDDING_DIMENSION, EMBEDDING_MODEL, HASH_SEED, LLM_PROVIDER

logger = logging.getLogger(__name__)


def cosine_similarity(a: List[float], b: List[float]) -> float:
    """Compute cosine similarity between two vectors.

    Args:
        a: First vector as list of floats.
        b: Second vector as list of floats.

    Returns:
        Cosine similarity score in range [-1, 1], typically [0, 1] for normalized vectors.
    """
    a_arr = np.array(a, dtype=np.float32)
    b_arr = np.array(b, dtype=np.float32)
    norm_a = np.linalg.norm(a_arr)
    norm_b = np.linalg.norm(b_arr)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a_arr, b_arr) / (norm_a * norm_b))


class _HashEmbedder:
    """Deterministic embedding using seeded hash-based RNG.

    Generates consistent 384-dimensional embeddings from text.
    Useful for testing and fallback when API embedders unavailable.
    """

    def __init__(self) -> None:
        """Initialize with fixed seed for determinism."""
        self.seed: int = HASH_SEED
        self.embedding_dim: int = EMBEDDING_DIMENSION

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed multiple documents.

        Args:
            texts: List of text strings to embed.

        Returns:
            List of embedding vectors, one per input text.
        """
        return [self._embed_single(text) for text in texts]

    def embed_query(self, text: str) -> List[float]:
        """Embed a single query text.

        Args:
            text: Text string to embed.

        Returns:
            Embedding vector.
        """
        return self._embed_single(text)

    def _embed_single(self, text: str) -> List[float]:
        """Generate deterministic embedding for a single text.

        Args:
            text: Text to embed.

        Returns:
            Embedding vector of dimension 384.
        """
        hash_val = hash(text)
        rng = np.random.RandomState(self.seed ^ (hash_val & 0xFFFFFFFF))
        embedding = rng.normal(0, 1, self.embedding_dim).astype(np.float32)
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm
        return embedding.tolist()


def get_embedding_function():
    """Get embedding function based on LLM_PROVIDER configuration.

    Returns:
        Embedder instance with embed_documents() and embed_query() methods.
        Falls back to _HashEmbedder if configured provider unavailable.

    Raises:
        No exceptions — always returns a working embedder.
    """
    if LLM_PROVIDER == "openai":
        try:
            from langchain_openai import OpenAIEmbeddings

            from app.config import OPENAI_API_KEY

            if OPENAI_API_KEY:
                logger.info("Using OpenAI embeddings with model: %s", EMBEDDING_MODEL)
                return OpenAIEmbeddings(model=EMBEDDING_MODEL)
        except ImportError:
            logger.warning(
                "OpenAI embeddings requested but langchain_openai not installed"
            )
    elif LLM_PROVIDER == "ollama":
        try:
            from langchain_community.embeddings import OllamaEmbeddings

            logger.info("Using Ollama embeddings with model: nomic-embed-text")
            return OllamaEmbeddings(model="nomic-embed-text")
        except ImportError:
            logger.warning(
                "Ollama embeddings requested but langchain_community not installed"
            )

    logger.warning("Falling back to deterministic hash-based embedder")
    return _HashEmbedder()
