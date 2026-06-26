"""
This module owns interaction logging — the final observability layer of every agent run.
It writes the complete interaction record to two places: the SQLite interactions table
(for queryable history) and a JSON file in logs/ (for audit trails and debugging).
It also handles the edge case of untracked interactions when ticket creation fails.
It does NOT own ticket creation, escalation logic, or the LangGraph routing.
"""

import json
import logging
import os
import uuid
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Dict, Any

from src.db.database import get_db_connection

# TYPE_CHECKING guard prevents a circular import at runtime — AgentState imports
# from tools, and logger would create a cycle if it imported AgentState directly.
if TYPE_CHECKING:
    from src.agent.state import AgentState

from dotenv import load_dotenv

# Ensure environment variables are loaded
load_dotenv()

logger = logging.getLogger("eko_claw.tools.logger")

DEFAULT_LOGS_DIR = os.getenv(
    "LOG_DIR",
    os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "logs"
    )
)


def _build_interaction_record(state: "AgentState", interaction_id: str, created_at: str) -> Dict[str, Any]:
    """
    Assembles the full interaction record dictionary from agent state.
    Kept separate so both the DB write and the JSON file write use identical data.

    Args:
        state: The final AgentState after the graph has completed.
        interaction_id: Pre-generated UUID for this interaction.
        created_at: ISO 8601 timestamp string.

    Returns:
        Dict[str, Any]: Flat dictionary suitable for both SQLite insertion and JSON serialization.
    """
    # Derive the outcome label from state — this tells ops at a glance what the agent decided
    if state.get("escalated"):
        outcome = "ESCALATED"
    elif state.get("ticket_id") and not state.get("draft_response"):
        outcome = "TICKETED"
    else:
        outcome = "ANSWERED"

    tools_used = [call.get("tool") for call in state.get("tool_calls_made", []) if call.get("tool")]

    return {
        "interaction_id": interaction_id,
        "ticket_id": state.get("ticket_id"),
        "query": state.get("query", ""),
        "intent": state.get("intent", "UNKNOWN"),
        "outcome": outcome,
        "confidence_score": state.get("confidence_score", 0.0),
        "tools_used": tools_used,
        "response_given": state.get("draft_response"),
        "escalated": state.get("escalated", False),
        "escalation_note": state.get("escalation_note"),
        "tool_calls_made": state.get("tool_calls_made", []),
        "error_trace": state.get("error_trace", []),
        "created_at": created_at
    }


def _write_interaction_json(interaction_record: Dict[str, Any], logs_dir: str) -> str:
    """
    Writes the interaction record to a timestamped JSON file in the logs directory.

    Args:
        interaction_record: The full interaction dictionary.
        logs_dir: Target directory for log files.

    Returns:
        str: The absolute path to the written log file.
    """
    os.makedirs(logs_dir, exist_ok=True)

    timestamp_compact = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    ticket_id = interaction_record.get("ticket_id") or "no_ticket"
    log_filename = f"interaction_{timestamp_compact}_{ticket_id}.json"
    log_file_path = os.path.join(logs_dir, log_filename)

    with open(log_file_path, "w", encoding="utf-8") as log_file:
        json.dump(interaction_record, log_file, indent=2, ensure_ascii=False)

    return log_file_path


def log_interaction(
    state: "AgentState",
    db_path: str | None = None,
    logs_dir: str | None = None
) -> None:
    """
    Writes the complete agent interaction to the SQLite interactions table and to a JSON log file.
    This is always the last tool called in the LangGraph graph — log_node calls this unconditionally.

    The dual-write strategy (DB + filesystem) ensures that even if the database is unavailable,
    there is always a recoverable audit trail on disk.

    Args:
        state (AgentState): The fully populated agent state after graph execution completes.
        db_path (str): Optional override for the SQLite database path.
        logs_dir (str): Optional override for the logs directory.

    Returns:
        None

    Side Effects:
        - Writes one row to the SQLite interactions table.
        - Writes one JSON file to the logs/ directory.

    When it should NOT be called:
        - Do NOT call mid-graph — this is a terminal logging step only.
        - Do NOT call without a populated state; at minimum, state["query"] must be set.
    """
    if db_path is None:
        db_path = os.getenv("SQLITE_DB_PATH", "eko_support.db")
    if logs_dir is None:
        logs_dir = os.getenv("LOG_DIR", "logs")

    interaction_id = str(uuid.uuid4())
    created_at = datetime.now(timezone.utc).isoformat()

    interaction_record = _build_interaction_record(state, interaction_id, created_at)

    # Write to filesystem first — this never fails silently on the caller
    try:
        log_file_path = _write_interaction_json(interaction_record, logs_dir)
        logger.info(f"Interaction log written: {log_file_path}")
    except Exception as file_write_error:
        logger.error(
            f"Failed to write interaction JSON log: {str(file_write_error)}",
            exc_info=True
        )

    # Write to SQLite interactions table — keep tools_used and tool_calls_made as JSON strings
    try:
        with get_db_connection(db_path) as conn:
            conn.execute(
                """
                INSERT INTO interactions
                    (interaction_id, ticket_id, query, outcome, confidence_score,
                     tools_used, response_given, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    interaction_id,
                    interaction_record["ticket_id"],
                    interaction_record["query"],
                    interaction_record["outcome"],
                    interaction_record["confidence_score"],
                    json.dumps(interaction_record["tools_used"]),
                    interaction_record["response_given"],
                    created_at
                )
            )
        logger.info(
            f"Interaction {interaction_id} persisted to DB | "
            f"Outcome: {interaction_record['outcome']} | "
            f"Ticket: {interaction_record['ticket_id'] or 'none'}"
        )
    except Exception as db_write_error:
        logger.error(
            f"Failed to persist interaction {interaction_id} to SQLite: {str(db_write_error)}",
            exc_info=True
        )
        # The JSON file was already written — no data loss, just DB inconsistency


def log_untracked_interaction(
    query: str,
    error_context: str,
    logs_dir: str | None = None
) -> None:
    """
    Writes a minimal interaction record when ticket creation fails and no ticket_id exists.
    This implements the exception handling philosophy: there is always a next step.
    The raw query is never silently dropped — it ends up in a recoverable log file.

    Args:
        query (str): The original customer query that could not be ticketed.
        error_context (str): Description of why the normal logging path failed.
        logs_dir (str): Optional override for the logs directory.

    Returns:
        None

    Side Effects:
        Writes one JSON file to the logs/ directory prefixed with "untracked_".
    """
    if logs_dir is None:
        logs_dir = os.getenv("LOG_DIR", "logs")
    os.makedirs(logs_dir, exist_ok=True)

    timestamp_compact = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log_filename = f"untracked_{timestamp_compact}.json"
    log_file_path = os.path.join(logs_dir, log_filename)

    untracked_payload = {
        "type": "UNTRACKED_INTERACTION",
        "query": query,
        "error_context": error_context,
        "manual_review_required": True,
        "created_at": datetime.now(timezone.utc).isoformat()
    }

    try:
        with open(log_file_path, "w", encoding="utf-8") as log_file:
            json.dump(untracked_payload, log_file, indent=2, ensure_ascii=False)
        logger.warning(
            f"Untracked interaction written to {log_file_path}. "
            "Manual review required."
        )
    except Exception as fallback_write_error:
        # Last resort — at minimum we log to stdout so nothing is silently dropped
        logger.critical(
            f"CRITICAL: Failed to write untracked interaction log. "
            f"Query lost: '{query[:100]}'. Error: {str(fallback_write_error)}"
        )
