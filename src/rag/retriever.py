"""
This module owns the RAG retrieval and confidence scoring system.
It queries the ChromaDB vector store, converts distance scores to normalized
similarity metrics, and computes the agent's query-answering confidence score.
It does NOT own the database schema or the agent's LangGraph routing logic.
"""

import os
import logging
import threading
from typing import List, Dict, Tuple
from langchain_chroma import Chroma
from src.rag.pipeline import get_embedding_model

logger = logging.getLogger("eko_claw.rag.retriever")

# Global thread-safe vector store cache
_vector_store_instance: Chroma | None = None
_vector_store_persist_dir: str | None = None
_vector_store_lock = threading.Lock()


def get_vector_store(persist_dir: str | None = None) -> Chroma:
    """
    Returns a cached Chroma vector store instance, recreating it only if the path changes.
    """
    if persist_dir is None:
        persist_dir = os.getenv("CHROMA_PERSIST_DIR", "data/chroma_db")
    global _vector_store_instance, _vector_store_persist_dir
    with _vector_store_lock:
        if _vector_store_instance is None or _vector_store_persist_dir != persist_dir:
            logger.info(f"Initializing new Chroma connection pool to: {persist_dir}")
            embeddings = get_embedding_model()
            _vector_store_instance = Chroma(
                collection_name="eko_knowledge_base",
                persist_directory=persist_dir,
                embedding_function=embeddings
            )
            _vector_store_persist_dir = persist_dir
        return _vector_store_instance


def retrieve_similar_chunks(
    query: str,
    k: int = 5,
    persist_dir: str | None = None
) -> Tuple[List[Dict], float, bool]:
    """
    Queries ChromaDB for the top K chunks similar to the query, normalizes their similarity
    scores, and calculates the overall confidence score based on the average of the top 3 matches.
    
    This function is designed to never raise an exception; if the query or vector store fails,
    it returns empty lists with a 0.0 confidence score and an error flag.
    
    Args:
        query: The customer support query string.
        k: The number of top chunks to search for. Default is 5.
        persist_dir: The directory where ChromaDB is persisted.
        
    Returns:
        Tuple[List[Dict], float, bool]:
            - List of dictionaries containing:
                - "content": Text content of the chunk.
                - "source": Source filename.
                - "similarity_score": Calculated similarity score [0, 1].
            - confidence_score: The average of the top 3 similarity scores.
            - is_error: A boolean flag indicating whether the search failed.
    """
    if persist_dir is None:
        persist_dir = os.getenv("CHROMA_PERSIST_DIR", "data/chroma_db")
    try:
        # Check if the persistence directory exists and is not empty before accessing
        if not os.path.exists(persist_dir) or not os.listdir(persist_dir):
            logger.warning(f"ChromaDB directory is missing or empty at: {persist_dir}")
            return [], 0.0, True

        vector_store = get_vector_store(persist_dir)

        # Check if the collection has documents
        try:
            count = vector_store._collection.count()
            if count == 0:
                logger.warning("ChromaDB collection 'eko_knowledge_base' is empty.")
                return [], 0.0, True
        except Exception as count_err:
            logger.warning(f"Failed to fetch document count: {str(count_err)}")
            return [], 0.0, True

        # Retrieve documents along with their distances.
        # ChromaDB default metric is L2 squared distance.
        results = vector_store.similarity_search_with_score(query, k=k)
        
        retrieval_chunks: List[Dict] = []
        similarity_scores: List[float] = []

        for doc, distance in results:
            # Map squared L2 distance [0, inf) to similarity score [0, 1].
            # When distance is 0, similarity is 1.0. As distance grows, similarity approaches 0.
            similarity = 1.0 / (1.0 + distance)
            
            chunk_record = {
                "content": doc.page_content,
                "source": doc.metadata.get("source", "unknown.md"),
                "similarity_score": round(similarity, 4)
            }
            retrieval_chunks.append(chunk_record)
            similarity_scores.append(similarity)
            
        # Calculate confidence score: average of the top 3 similarity scores.
        # Sort in descending order to make sure we take the top 3.
        similarity_scores.sort(reverse=True)
        top_scores = similarity_scores[:3]
        
        if top_scores:
            confidence_score = sum(top_scores) / len(top_scores)
        else:
            confidence_score = 0.0

        logger.info(
            f"RAG search successful. Found {len(retrieval_chunks)} chunks. "
            f"Confidence score (avg of top 3): {confidence_score:.4f}"
        )
        return retrieval_chunks, round(confidence_score, 4), False

    except Exception as search_error:
        # Recover gracefully without raising, flagging is_error so LangGraph can route to escalation
        logger.error(f"Error querying ChromaDB vector store: {str(search_error)}", exc_info=True)
        return [], 0.0, True
