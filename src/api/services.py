"""
Service layer for FastAPI endpoints.
Encapsulates database access, filesystem checks, RAG, Gemini model configuration, and LangGraph workflow executions.
"""

import os
import json
import logging
import time
from typing import Dict, Any

from fastapi import HTTPException, status
import google.generativeai as genai

from src.agent.loop import run_agent
from src.db.database import get_db_connection
from src.tools.logger import DEFAULT_LOGS_DIR
from src.rag.retriever import get_vector_store
from src.agent.gemini_client import configure_gemini

logger = logging.getLogger("eko_claw.api.services")


def query_service(query: str) -> dict:
    """
    Orchestrates query execution through the LangGraph loop, processes outcomes,
    calculates tools used, and computes total execution duration.
    """
    start_time = time.perf_counter()
    try:
        # Run agent loop synchronously
        final_state = run_agent(query)
    except Exception as e:
        logger.error(f"Agent graph execution encountered a fatal crash: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Agent workflow invocation failed: {str(e)}"
        )
    duration_ms = round((time.perf_counter() - start_time) * 1000, 2)
    
    # Extract outcome
    if final_state.get("escalated"):
        outcome = "ESCALATED"
    elif final_state.get("ticket_id") and not final_state.get("draft_response"):
        outcome = "TICKETED"
    else:
        outcome = "ANSWERED"
        
    tools_used = [call.get("tool") for call in final_state.get("tool_calls_made", []) if call.get("tool")]

    return {
        "query": query,
        "intent": final_state.get("intent", "UNKNOWN"),
        "severity": final_state.get("severity", "LOW"),
        "outcome": outcome,
        "confidence_score": final_state.get("confidence_score", 0.0),
        "response": final_state.get("draft_response"),
        "ticket_id": final_state.get("ticket_id"),
        "escalated": bool(final_state.get("escalated", False)),
        "escalation_note": final_state.get("escalation_note"),
        "tools_used": tools_used,
        "processing_time_ms": duration_ms
    }


def _find_json_log_file(ticket_id: str, logs_dir: str) -> str | None:
    if not os.path.exists(logs_dir):
        return None
    try:
        for filename in os.listdir(logs_dir):
            if filename.endswith(f"_{ticket_id}.json"):
                return os.path.join(logs_dir, filename)
    except Exception as e:
        logger.error(f"Error scanning logs directory for ticket {ticket_id}: {str(e)}")
    return None


def logs_service(ticket_id: str) -> Dict[str, Any]:
    """
    Locates the interaction log file for the specified ticket ID on disk.
    If not found, queries the SQLite database interactions table as a fallback.
    """
    log_file_path = _find_json_log_file(ticket_id, DEFAULT_LOGS_DIR)
    if log_file_path and os.path.exists(log_file_path):
        try:
            with open(log_file_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Failed parsing log file at {log_file_path}: {str(e)}. Falling back to DB.")
            
    try:
        with get_db_connection() as conn:
            row = conn.execute(
                "SELECT * FROM interactions WHERE ticket_id = ?",
                (ticket_id,)
            ).fetchone()
            
        if row:
            record = dict(row)
            try:
                record["tools_used"] = json.loads(record["tools_used"]) if record.get("tools_used") else []
            except Exception:
                pass
            return record
    except Exception as e:
        logger.error(f"Failed searching DB interactions log table: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Database access error querying interaction logs."
        )
        
    raise HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail=f"Interaction log for ticket {ticket_id} could not be located."
    )


def health_service() -> Dict[str, Any]:
    """
    Executes health checks on core resources: SQLite DB connectivity, ChromaDB index count,
    and Gemini API connectivity.
    """
    db_status = "ok"
    chromadb_status = "ok"
    gemini_status = "ok"
    status_overall = "healthy"
    
    # 1. Verify SQLite connectivity
    try:
        with get_db_connection() as conn:
            conn.execute("SELECT 1").fetchone()
    except Exception as e:
        db_status = f"unhealthy: {str(e)}"
        status_overall = "degraded"
        
    # 2. Verify ChromaDB vector store
    try:
        vector_store = get_vector_store()
        vector_store._collection.count()
    except Exception as e:
        chromadb_status = f"unhealthy: {str(e)}"
        status_overall = "degraded"
        
    # 3. Verify Gemini API connectivity
    try:
        if not configure_gemini():
            raise ValueError("No Gemini/Google API key found or configure failed")
        genai.list_models()
    except Exception as e:
        gemini_status = f"unhealthy: {str(e)}"
        status_overall = "degraded"
        
    return {
        "status": status_overall,
        "sqlite": "ok" if "unhealthy" not in db_status else db_status,
        "chromadb": "ok" if "unhealthy" not in chromadb_status else chromadb_status,
        "gemini": "ok" if "unhealthy" not in gemini_status else gemini_status
    }
