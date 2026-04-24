"""Vector store implementations for persona embeddings.

Supports Chroma (default) and FAISS backends with pluggable switching.
Singleton pattern ensures single instance per process.
"""

import logging
from typing import List, Optional, Tuple

import numpy as np

from app.config import (
    EMBEDDING_DIMENSION,
    SEARCH_TOP_K,
    VECTOR_STORE_TYPE,
)
from app.embeddings import cosine_similarity, get_embedding_function

logger = logging.getLogger(__name__)

_vector_store_instance: Optional["VectorStore"] = None


class VectorStore:
    """Base class for vector store implementations."""

    def upsert_personas(self, personas: dict[str, str]) -> None:
        """Upsert persona embeddings into store.

        Args:
            personas: Dict mapping bot_id to persona description.
        """
        raise NotImplementedError

    def query(self, text: str, top_k: int = SEARCH_TOP_K) -> List[Tuple[str, float]]:
        """Query for similar personas.

        Args:
            text: Query text to find similar personas.
            top_k: Maximum number of results to return.

        Returns:
            List of (bot_id, similarity_score) tuples sorted by score descending.
        """
        raise NotImplementedError


class _ChromaStore(VectorStore):
    """Chroma-backed vector store for in-memory persona embeddings."""

    def __init__(self) -> None:
        """Initialize Chroma in-memory client."""
        import chromadb

        self.client = chromadb.Client()
        self.embedder = get_embedding_function()
        self.collection = self.client.create_collection(
            name="personas",
            metadata={"hnsw:space": "cosine"},
        )
        self.bot_ids: List[str] = []
        logger.debug("Initialized Chroma vector store")

    def upsert_personas(self, personas: dict[str, str]) -> None:
        """Upsert persona embeddings into Chroma collection.

        Args:
            personas: Dict mapping bot_id to persona description.
        """
        self.bot_ids = list(personas.keys())
        texts = list(personas.values())

        embeddings = self.embedder.embed_documents(texts)

        self.collection.upsert(
            ids=self.bot_ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=[{"bot_id": bot_id} for bot_id in self.bot_ids],
        )
        logger.info("Upserted %d personas into Chroma", len(personas))

    def query(self, text: str, top_k: int = SEARCH_TOP_K) -> List[Tuple[str, float]]:
        """Query Chroma for similar personas.

        Args:
            text: Query text.
            top_k: Max results to return.

        Returns:
            List of (bot_id, similarity_score) tuples.
        """
        query_embedding = self.embedder.embed_query(text)

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, len(self.bot_ids)) if self.bot_ids else 0,
        )

        if not results["ids"] or not results["ids"][0]:
            return []

        similarities = []
        for i, bot_id in enumerate(results["ids"][0]):
            distance = results["distances"][0][i] if results["distances"] else 0
            similarity = 1.0 - distance
            similarities.append((bot_id, similarity))

        return sorted(similarities, key=lambda x: x[1], reverse=True)


class _FAISSStore(VectorStore):
    """FAISS-backed vector store for persona embeddings."""

    def __init__(self) -> None:
        """Initialize FAISS index."""
        import faiss

        self.faiss = faiss
        self.embedder = get_embedding_function()
        self.index: Optional[faiss.IndexFlatIP] = None
        self.bot_ids: List[str] = []
        logger.debug("Initialized FAISS vector store")

    def upsert_personas(self, personas: dict[str, str]) -> None:
        """Upsert persona embeddings into FAISS index.

        Args:
            personas: Dict mapping bot_id to persona description.
        """
        self.bot_ids = list(personas.keys())
        texts = list(personas.values())

        embeddings = self.embedder.embed_documents(texts)
        embeddings_arr = np.array(embeddings, dtype=np.float32)

        embeddings_arr = embeddings_arr / (
            np.linalg.norm(embeddings_arr, axis=1, keepdims=True) + 1e-10
        )

        self.index = self.faiss.IndexFlatIP(embeddings_arr.shape[1])
        self.index.add(embeddings_arr)

        logger.info("Upserted %d personas into FAISS", len(personas))

    def query(self, text: str, top_k: int = SEARCH_TOP_K) -> List[Tuple[str, float]]:
        """Query FAISS for similar personas.

        Args:
            text: Query text.
            top_k: Max results to return.

        Returns:
            List of (bot_id, similarity_score) tuples.
        """
        if not self.index or not self.bot_ids:
            return []

        query_embedding = self.embedder.embed_query(text)
        query_arr = np.array([query_embedding], dtype=np.float32)
        query_arr = query_arr / (np.linalg.norm(query_arr, axis=1, keepdims=True) + 1e-10)

        distances, indices = self.index.search(query_arr, min(top_k, len(self.bot_ids)))

        similarities = []
        for i, idx in enumerate(indices[0]):
            if idx != -1 and idx < len(self.bot_ids):
                bot_id = self.bot_ids[idx]
                similarity = float(distances[0][i])
                similarities.append((bot_id, similarity))

        return sorted(similarities, key=lambda x: x[1], reverse=True)


def get_vector_store() -> VectorStore:
    """Get cached vector store instance.

    Returns:
        VectorStore instance (Chroma or FAISS based on VECTOR_STORE_TYPE).
    """
    global _vector_store_instance

    if _vector_store_instance is None:
        if VECTOR_STORE_TYPE == "faiss":
            logger.info("Creating FAISS vector store")
            _vector_store_instance = _FAISSStore()
        else:
            logger.info("Creating Chroma vector store")
            _vector_store_instance = _ChromaStore()

    return _vector_store_instance


def bootstrap_personas() -> None:
    """Initialize vector store with bot personas.

    Must be called once at startup to populate the vector store.
    """
    from app.config import BOT_PERSONAS

    store = get_vector_store()
    store.upsert_personas(BOT_PERSONAS)
    logger.info("Bootstrap personas completed")
