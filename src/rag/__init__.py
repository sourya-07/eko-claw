"""
RAG package initialization exposing document ingestion and retrieval engines.
"""

from src.rag.pipeline import ingest_knowledge_base, load_knowledge_documents, split_documents
from src.rag.retriever import retrieve_similar_chunks

__all__ = [
    "ingest_knowledge_base",
    "load_knowledge_documents",
    "split_documents",
    "retrieve_similar_chunks",
]
