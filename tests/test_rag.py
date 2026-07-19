"""
Tests for RAG System
"""

import pytest
from rag_system import (
    Document,
    Chunk,
    TextChunker,
    EmbeddingService,
    VectorStore,
    RAGPipeline,
)


class TestTextChunker:
    def test_fixed_size_chunk(self):
        chunker = TextChunker(chunk_size=100, strategy="fixed")
        doc = Document(content="A" * 500)
        chunks = chunker.chunk(doc)
        assert len(chunks) > 0
        assert all(len(c.content) <= 100 for c in chunks)

    def test_recursive_chunk(self):
        chunker = TextChunker(chunk_size=200, strategy="recursive")
        doc = Document(content="Paragraph one.\n\nParagraph two.\n\nParagraph three.")
        chunks = chunker.chunk(doc)
        assert len(chunks) >= 1


class TestEmbeddingService:
    def test_embed(self):
        service = EmbeddingService(dimension=128)
        embeddings = service.embed(["hello world", "test text"])
        assert len(embeddings) == 2
        assert len(embeddings[0]) == 128

    def test_embed_query(self):
        service = EmbeddingService(dimension=128)
        embedding = service.embed_query("test")
        assert len(embedding) == 128


class TestVectorStore:
    def test_add_and_search(self):
        store = VectorStore()
        chunks = [
            Chunk(
                id="1",
                document_id="doc1",
                content="Hello world",
                embedding=[0.1, 0.2, 0.3, 0.4, 0.5],
            ),
            Chunk(
                id="2",
                document_id="doc1",
                content="Test content",
                embedding=[0.5, 0.4, 0.3, 0.2, 0.1],
            ),
        ]
        store.add(chunks)
        assert store.count() == 2

        results = store.search([0.1, 0.2, 0.3, 0.4, 0.5], top_k=1)
        assert len(results) == 1
        assert results[0].chunk.id == "1"

    def test_delete(self):
        store = VectorStore()
        chunks = [
            Chunk(id="1", document_id="doc1", content="A", embedding=[1, 0, 0]),
            Chunk(id="2", document_id="doc2", content="B", embedding=[0, 1, 0]),
        ]
        store.add(chunks)
        deleted = store.delete("doc1")
        assert deleted == 1
        assert store.count() == 1


class TestRAGPipeline:
    def test_ingest_and_query(self):
        pipeline = RAGPipeline()
        docs = [
            Document(content="Python is a programming language"),
            Document(content="AI uses machine learning"),
        ]
        result = pipeline.ingest(docs)
        assert result["documents_ingested"] == 2
        assert result["chunks_created"] > 0

        response = pipeline.query("What is Python?")
        assert response.answer
        assert response.confidence >= 0
