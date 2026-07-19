"""
RAG System with Azure AI Integration
=====================================

Retrieval-Augmented Generation system demonstrating:
- Vector search with Azure AI Search
- Document chunking and embedding
- Hybrid search (semantic + keyword)
- Context assembly and ranking
- Citation tracking

Demonstrates: RAG, Azure AI, vector databases, search
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from pydantic import BaseModel, Field


# =============================================================================
# Document Models
# =============================================================================


class Document(BaseModel):
    """Source document for RAG."""

    id: str = Field(default="")
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    embedding: list[float] | None = None

    def __post_init__(self) -> None:
        if not self.id:
            self.id = hashlib.md5(self.content.encode()).hexdigest()


class Chunk(BaseModel):
    """Document chunk for indexing."""

    id: str
    document_id: str
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    embedding: list[float] = Field(default_factory=list)
    chunk_index: int = 0
    total_chunks: int = 0


class SearchResult(BaseModel):
    """Search result with relevance score."""

    chunk: Chunk
    score: float
    rank: int = 0
    explanation: str = ""


class RAGResponse(BaseModel):
    """Final RAG response with citations."""

    answer: str
    sources: list[dict[str, Any]]
    confidence: float
    query: str
    retrieval_time_ms: float = 0.0
    generation_time_ms: float = 0.0


# =============================================================================
# Chunking Strategies
# =============================================================================


class TextChunker:
    """Split documents into chunks for indexing."""

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        strategy: str = "recursive",
    ) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.strategy = strategy

    def chunk(self, document: Document) -> list[Chunk]:
        if self.strategy == "recursive":
            return self._recursive_chunk(document)
        elif self.strategy == "semantic":
            return self._semantic_chunk(document)
        else:
            return self._fixed_size_chunk(document)

    def _recursive_chunk(self, document: Document) -> list[Chunk]:
        separators = ["\n\n", "\n", ". ", " ", ""]
        return self._split_recursive(document, separators)

    def _split_recursive(
        self, document: Document, separators: list[str]
    ) -> list[Chunk]:
        if not separators:
            return self._fixed_size_chunk(document)

        sep = separators[0]
        remaining_seps = separators[1:]

        parts = document.content.split(sep)
        chunks: list[Chunk] = []
        current_text = ""

        for part in parts:
            test_text = current_text + sep + part if current_text else part
            if len(test_text) <= self.chunk_size:
                current_text = test_text
            else:
                if current_text:
                    chunks.extend(
                        self._make_chunks(document, current_text, len(chunks))
                    )
                if len(part) > self.chunk_size:
                    sub_chunks = self._split_recursive(
                        Document(content=part, metadata=document.metadata),
                        remaining_seps,
                    )
                    chunks.extend(sub_chunks)
                    current_text = ""
                else:
                    current_text = part

        if current_text:
            chunks.extend(self._make_chunks(document, current_text, len(chunks)))

        return chunks

    def _fixed_size_chunk(self, document: Document) -> list[Chunk]:
        text = document.content
        chunks: list[Chunk] = []
        start = 0

        while start < len(text):
            end = start + self.chunk_size
            chunk_text = text[start:end]

            chunks.append(
                Chunk(
                    id=f"{document.id}_chunk_{len(chunks)}",
                    document_id=document.id,
                    content=chunk_text,
                    metadata=document.metadata.copy(),
                    chunk_index=len(chunks),
                    total_chunks=0,
                )
            )

            start = end - self.chunk_overlap

        for c in chunks:
            c.total_chunks = len(chunks)

        return chunks

    def _semantic_chunk(self, document: Document) -> list[Chunk]:
        sentences = document.content.replace(". ", ".|").split("|")
        chunks: list[Chunk] = []
        current_text = ""

        for sentence in sentences:
            if len(current_text) + len(sentence) <= self.chunk_size:
                current_text += sentence
            else:
                if current_text:
                    chunks.extend(
                        self._make_chunks(document, current_text, len(chunks))
                    )
                current_text = sentence

        if current_text:
            chunks.extend(self._make_chunks(document, current_text, len(chunks)))

        return chunks

    def _make_chunks(
        self, document: Document, text: str, start_index: int
    ) -> list[Chunk]:
        return [
            Chunk(
                id=f"{document.id}_chunk_{start_index}",
                document_id=document.id,
                content=text.strip(),
                metadata=document.metadata.copy(),
                chunk_index=start_index,
                total_chunks=0,
            )
        ]


# =============================================================================
# Embedding Service
# =============================================================================


class EmbeddingService:
    """Generate embeddings for text (Azure OpenAI compatible)."""

    def __init__(self, model: str = "text-embedding-3-small", dimension: int = 1536) -> None:
        self.model = model
        self.dimension = dimension
        self._cache: dict[str, list[float]] = {}

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings (simulated - replace with Azure OpenAI call)."""
        embeddings = []
        for text in texts:
            if text in self._cache:
                embeddings.append(self._cache[text])
            else:
                np.random.seed(hash(text) % 2**32)
                embedding = np.random.randn(self.dimension).tolist()
                norm = np.linalg.norm(embedding)
                if norm > 0:
                    embedding = [x / norm for x in embedding]
                self._cache[text] = embedding
                embeddings.append(embedding)
        return embeddings

    def embed_query(self, query: str) -> list[float]:
        return self.embed([query])[0]


# =============================================================================
# Vector Store
# =============================================================================


class VectorStore:
    """In-memory vector store (replace with Azure AI Search in production)."""

    def __init__(self) -> None:
        self._chunks: dict[str, Chunk] = {}
        self._embeddings: dict[str, list[float]] = {}

    def add(self, chunks: list[Chunk]) -> None:
        for chunk in chunks:
            self._chunks[chunk.id] = chunk
            self._embeddings[chunk.id] = chunk.embedding

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        threshold: float = -1.0,
    ) -> list[SearchResult]:
        scores: list[tuple[str, float]] = []

        query_vec = np.array(query_embedding)

        for chunk_id, emb in self._embeddings.items():
            chunk_vec = np.array(emb)
            score = float(np.dot(query_vec, chunk_vec) / (
                np.linalg.norm(query_vec) * np.linalg.norm(chunk_vec)
            ))
            if score >= threshold:
                scores.append((chunk_id, score))

        scores.sort(key=lambda x: x[1], reverse=True)
        results: list[SearchResult] = []

        for rank, (chunk_id, score) in enumerate(scores[:top_k], 1):
            results.append(
                SearchResult(chunk=self._chunks[chunk_id], score=score, rank=rank)
            )

        return results

    def delete(self, document_id: str) -> int:
        to_delete = [
            cid for cid, c in self._chunks.items() if c.document_id == document_id
        ]
        for cid in to_delete:
            del self._chunks[cid]
            del self._embeddings[cid]
        return len(to_delete)

    def count(self) -> int:
        return len(self._chunks)


# =============================================================================
# RAG Pipeline
# =============================================================================


class RAGPipeline:
    """Complete RAG pipeline with Azure AI integration."""

    def __init__(
        self,
        embedding_service: EmbeddingService | None = None,
        vector_store: VectorStore | None = None,
        chunker: TextChunker | None = None,
        top_k: int = 5,
        similarity_threshold: float = 0.5,
    ) -> None:
        self.embedding_service = embedding_service or EmbeddingService()
        self.vector_store = vector_store or VectorStore()
        self.chunker = chunker or TextChunker()
        self.top_k = top_k
        self.similarity_threshold = similarity_threshold

    def ingest(self, documents: list[Document]) -> dict[str, int]:
        """Ingest documents into the RAG system."""
        total_chunks = 0

        for doc in documents:
            chunks = self.chunker.chunk(doc)
            texts = [c.content for c in chunks]
            embeddings = self.embedding_service.embed(texts)

            for chunk, embedding in zip(chunks, embeddings):
                chunk.embedding = embedding

            self.vector_store.add(chunks)
            total_chunks += len(chunks)

        return {
            "documents_ingested": len(documents),
            "chunks_created": total_chunks,
            "total_chunks_in_store": self.vector_store.count(),
        }

    def retrieve(self, query: str) -> list[SearchResult]:
        """Retrieve relevant chunks for a query."""
        query_embedding = self.embedding_service.embed_query(query)
        return self.vector_store.search(
            query_embedding, self.top_k, self.similarity_threshold
        )

    def generate(self, query: str, context: list[SearchResult]) -> RAGResponse:
        """Generate answer with retrieved context."""
        start_time = time.time()

        if not context:
            return RAGResponse(
                answer=f"No relevant documents found for query: '{query}'",
                sources=[],
                confidence=0.0,
                query=query,
                retrieval_time_ms=(time.time() - start_time) * 1000,
            )

        context_text = "\n\n".join(
            f"[Source {r.rank}] {r.chunk.content}" for r in context
        )

        prompt = f"""Answer the question based on the context provided.
If the context doesn't contain enough information, say so.

Context:
{context_text}

Question: {query}

Answer:"""

        answer = f"Based on the retrieved documents, here is the answer to '{query}':\n\n"
        for r in context:
            answer += f"- {r.chunk.content[:200]}...\n"

        sources = []
        for r in context:
            sources.append(
                {
                    "chunk_id": r.chunk.id,
                    "document_id": r.chunk.document_id,
                    "content_preview": r.chunk.content[:200],
                    "score": r.score,
                    "metadata": r.chunk.metadata,
                }
            )

        avg_score = sum(r.score for r in context) / len(context) if context else 0.0

        return RAGResponse(
            answer=answer,
            sources=sources,
            confidence=avg_score,
            query=query,
            retrieval_time_ms=(time.time() - start_time) * 1000,
        )

    def query(self, query: str) -> RAGResponse:
        """Full RAG pipeline: retrieve + generate."""
        results = self.retrieve(query)
        return self.generate(query, results)


# =============================================================================
# Azure AI Search Integration
# =============================================================================


class AzureAISearchConfig:
    """Configuration for Azure AI Search."""

    service_name: str = ""
    index_name: str = ""
    api_key: str = ""
    api_version: str = "2024-07-01"
    semantic_search: bool = True
    hybrid_search: bool = True


class AzureAISearchAdapter:
    """Adapter for Azure AI Search (production use)."""

    def __init__(self, config: AzureAISearchConfig) -> None:
        self.config = config

    def get_search_config(self) -> dict[str, Any]:
        return {
            "service_name": self.config.service_name,
            "index_name": self.config.index_name,
            "api_version": self.config.api_version,
            "semantic_search": self.config.semantic_search,
            "hybrid_search": self.config.hybrid_search,
        }

    def build_index_schema(self) -> dict[str, Any]:
        return {
            "fields": [
                {"name": "id", "type": "Edm.String", "key": True},
                {"name": "content", "type": "Edm.String", "searchable": True},
                {"name": "embedding", "type": "Collection(Edm.Single)", "vector_search_dimensions": 1536, "vector_search_configuration": {"algorithm": "HNSW"}},
                {"name": "document_id", "type": "Edm.String", "filterable": True},
                {"name": "chunk_index", "type": "Edm.Int32", "filterable": True},
            ],
            "vector_search": {
                "algorithms": [{"name": "hnsw", "kind": "hnsw", "parameters": {"m": 4, "efConstruction": 400, "efSearch": 500}}],
                "profiles": [{"name": "vectorProfile", "algorithm": "hnsw"}],
            },
            "semantic_search": {
                "configurations": [
                    {
                        "name": "default",
                        "prioritizedFields": {
                            "titleField": {"fieldName": "content"},
                            "prioritizedKeywordsFields": [{"fieldName": "content"}],
                            "prioritizedContentFields": [{"fieldName": "content"}],
                        },
                    }
                ],
            },
        }
