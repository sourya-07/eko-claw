"""
This module contains the search_knowledge_base tool.
It wraps the RAG retriever logic, performing vector queries against ChromaDB
to return relevant chunks and calculate confidence scores.
It does NOT own the raw document ingestion, SQLite transactions, or classification logic.
"""

import logging
from typing import Dict, Any
from src.rag.retriever import retrieve_similar_chunks

logger = logging.getLogger("eko_claw.tools.knowledge")


def search_knowledge_base(query: str) -> Dict[str, Any]:
    """
    Searches Eko's internal knowledge base (FAQs, SOPs, policy docs) for chunks matching the query.
    Uses sentence-transformers to embed the query and searches ChromaDB for the top 5 matches.
    Computes a confidence score by averaging the top 3 similarity scores.
    
    Args:
        query (str): The customer support query or issue description. Must not be empty.
        
    Returns:
        Dict[str, Any]: A structured dictionary containing:
            - "retrieval_chunks" (list[dict]): Top 5 chunks. Each chunk contains "content", "metadata", and "similarity_score".
            - "confidence_score" (float): Average of the top 3 similarity scores.
            - "is_error" (bool): True if a failure occurred, False otherwise.
            
    Side Effects:
        Read-only. This tool performs no filesystem or database write operations.
        
    When it should NOT be called:
        - Do NOT call this tool with an empty or whitespace-only query.
        - Do NOT call this tool for generic greetings (e.g. "hi", "hello") where vector RAG search is redundant.
    """
    # Defensive checks on query input
    if not query or not query.strip():
        logger.warning("Empty query passed to search_knowledge_base.")
        return {
            "retrieval_chunks": [],
            "confidence_score": 0.0,
            "is_error": True
        }
        
    logger.info(f"Executing search_knowledge_base for query snippet: '{query[:50]}...'")
    
    # Delegate to the retriever, which handles scoring and exception recovery
    retrieval_chunks, confidence_score, is_error = retrieve_similar_chunks(query)
    
    # Return formatted result payload
    return {
        "retrieval_chunks": retrieval_chunks,
        "confidence_score": confidence_score,
        "is_error": is_error,
        "error_message": "" if not is_error else "Failed to retrieve knowledge chunks"
    }
