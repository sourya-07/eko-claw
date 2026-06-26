"""
This module owns ticket lifecycle management — creation, status updates, and record retrieval.
It writes to the SQLite tickets table and generates auto-incrementing EKO-YYYY-NNNN ticket IDs.
It does NOT own escalation logic, interaction logging, or any RAG/vector operations.
"""

import json
import logging
import sqlite3
from datetime import datetime, timezone
from typing import Dict, Any, List

from src.db.database import get_db_connection, initialize_database

logger = logging.getLogger("eko_claw.tools.tickets")

VALID_STATUSES = {"OPEN", "IN_PROGRESS", "ESCALATED", "RESOLVED", "CLOSED"}


def _generate_ticket_id(conn: sqlite3.Connection) -> str:
    """
    Generates the next sequential ticket ID in the format EKO-YYYY-NNNN.
    Queries the tickets table to find the current max sequence number and increments it.
    Using the current year in the ID makes tickets self-documenting — ops staff can
    tell immediately whether a ticket is fresh or carried over from a prior cycle.

    Args:
        conn: An active SQLite connection.

    Returns:
        str: A ticket ID like EKO-2026-0042.
    """
    current_year = datetime.now(timezone.utc).year
    year_prefix = f"EKO-{current_year}-"

    row = conn.execute(
        "SELECT ticket_id FROM tickets WHERE ticket_id LIKE ? ORDER BY ticket_id DESC LIMIT 1",
        (f"{year_prefix}%",)
    ).fetchone()

    if row:
        # Extract the numeric sequence from the last ticket of this year
        last_sequence = int(row["ticket_id"].split("-")[-1])
        next_sequence = last_sequence + 1
    else:
        # First ticket of this calendar year
        next_sequence = 1

    return f"{year_prefix}{next_sequence:04d}"


def create_ticket(
    query: str,
    intent: str,
    severity: str,
    retrieval_chunks: List[Dict[str, Any]],
    confidence_score: float,
    db_path: str | None = None
) -> Dict[str, Any]:
    """
    Creates a new support ticket in the SQLite tickets table. Assigns it an auto-incremented
    ticket ID, sets initial status to OPEN, and stores the retrieval context.

    The assigned_to field is set at ticket creation based on severity, not at escalation time —
    this ensures the ticket is always routable even if the escalation tool fails later.

    Args:
        query (str): The raw customer support query.
        intent (str): Classified intent (e.g. PAYMENT_ISSUE, KYC_ISSUE).
        severity (str): Severity level — LOW, MEDIUM, HIGH, or CRITICAL.
        retrieval_chunks (List[Dict]): Top knowledge base chunks retrieved for this query.
        confidence_score (float): The RAG confidence score at the time of ticket creation.
        db_path (str): Optional override for the SQLite database path.

    Returns:
        Dict[str, Any]: The full ticket record as a dictionary, or an error dict if creation fails.
            Keys: ticket_id, query, intent, severity, status, confidence_score, assigned_to,
                  escalation_note, created_at, updated_at, resolved_at, is_error.

    Side Effects:
        Writes one row to the SQLite tickets table.

    When it should NOT be called:
        - Do NOT call with an empty query.
        - Do NOT call if the intent is GENERAL_INQUIRY with confidence >= 0.75 (use respond_node instead).
        - Do NOT call twice for the same interaction — check state.ticket_id first.
    """
    if not query or not query.strip():
        logger.error("create_ticket called with empty query. Refusing to create a junk ticket.")
        return {
            "ticket_id": None,
            "is_error": True,
            "error_message": "Query cannot be empty."
        }

    # Assign the ticket to the correct ops queue based on severity upfront.
    # This mirrors Eko's escalation matrix and avoids a second DB write just to set assigned_to.
    severity_to_assignee = {
        "LOW": "Support Staff",
        "MEDIUM": "Operations Team Lead",
        "HIGH": "Senior Operations Manager",
        "CRITICAL": "Head of Operations"
    }
    assigned_to = severity_to_assignee.get(severity, "Support Staff")

    now_iso = datetime.now(timezone.utc).isoformat()

    try:
        with get_db_connection(db_path) as conn:
            ticket_id = _generate_ticket_id(conn)

            conn.execute(
                """
                INSERT INTO tickets
                    (ticket_id, query, intent, severity, status, confidence_score,
                     assigned_to, escalation_note, created_at, updated_at, resolved_at)
                VALUES (?, ?, ?, ?, 'OPEN', ?, ?, NULL, ?, ?, NULL)
                """,
                (ticket_id, query, intent, severity, confidence_score, assigned_to, now_iso, now_iso)
            )

        ticket_record = {
            "ticket_id": ticket_id,
            "query": query,
            "intent": intent,
            "severity": severity,
            "status": "OPEN",
            "confidence_score": confidence_score,
            "assigned_to": assigned_to,
            "escalation_note": None,
            "created_at": now_iso,
            "updated_at": now_iso,
            "resolved_at": None,
            "is_error": False
        }

        logger.info(
            f"Ticket created: {ticket_id} | Intent: {intent} | "
            f"Severity: {severity} | Assigned to: {assigned_to}"
        )
        return ticket_record

    except Exception as db_write_error:
        logger.error(
            f"Failed to create ticket for query '{query[:60]}...': {str(db_write_error)}",
            exc_info=True
        )
        return {
            "ticket_id": None,
            "is_error": True,
            "error_message": str(db_write_error),
            "manual_review_required": True
        }


def update_ticket(
    ticket_id: str,
    status: str,
    notes: str,
    db_path: str | None = None
) -> Dict[str, Any]:
    """
    Updates the status and operational notes of an existing ticket.
    Sets resolved_at timestamp if the new status is RESOLVED or CLOSED.

    Args:
        ticket_id (str): The ticket to update (e.g. EKO-2026-0001).
        status (str): New status — must be one of OPEN, IN_PROGRESS, ESCALATED, RESOLVED, CLOSED.
        notes (str): Operational notes to append to the ticket's escalation_note field.
        db_path (str): Optional override for the SQLite database path.

    Returns:
        Dict[str, Any]: The updated ticket record, or an error dict if the update fails.

    Side Effects:
        Writes to the SQLite tickets table.

    When it should NOT be called:
        - Do NOT call with a status not in the valid set — it will be rejected.
        - Do NOT call before create_ticket — you need a valid ticket_id first.
    """
    if status not in VALID_STATUSES:
        logger.error(f"Invalid status '{status}' passed to update_ticket for {ticket_id}.")
        return {
            "ticket_id": ticket_id,
            "is_error": True,
            "error_message": f"'{status}' is not a valid ticket status. Use one of: {sorted(VALID_STATUSES)}"
        }

    now_iso = datetime.now(timezone.utc).isoformat()
    # Only set resolved_at when the ticket reaches a terminal state
    resolved_at = now_iso if status in {"RESOLVED", "CLOSED"} else None

    try:
        with get_db_connection(db_path) as conn:
            if resolved_at:
                conn.execute(
                    """
                    UPDATE tickets
                    SET status = ?, escalation_note = ?, updated_at = ?, resolved_at = ?
                    WHERE ticket_id = ?
                    """,
                    (status, notes, now_iso, resolved_at, ticket_id)
                )
            else:
                conn.execute(
                    """
                    UPDATE tickets
                    SET status = ?, escalation_note = ?, updated_at = ?
                    WHERE ticket_id = ?
                    """,
                    (status, notes, now_iso, ticket_id)
                )

            updated_row = conn.execute(
                "SELECT * FROM tickets WHERE ticket_id = ?",
                (ticket_id,)
            ).fetchone()

        if updated_row is None:
            logger.warning(f"update_ticket: ticket_id '{ticket_id}' not found after update.")
            return {
                "ticket_id": ticket_id,
                "is_error": True,
                "error_message": f"Ticket '{ticket_id}' not found in database."
            }

        ticket_record = dict(updated_row)
        ticket_record["is_error"] = False

        logger.info(f"Ticket {ticket_id} updated to status: {status}")
        return ticket_record

    except Exception as db_update_error:
        logger.error(
            f"Failed to update ticket {ticket_id} to status '{status}': {str(db_update_error)}",
            exc_info=True
        )
        return {
            "ticket_id": ticket_id,
            "is_error": True,
            "error_message": str(db_update_error)
        }


def get_ticket(ticket_id: str, db_path: str | None = None) -> Dict[str, Any]:
    """
    Fetches a single ticket record from SQLite by its ticket ID.

    Args:
        ticket_id (str): The Eko ticket ID (e.g. EKO-2026-0001).
        db_path (str): Optional override for the SQLite database path.

    Returns:
        Dict[str, Any]: The ticket record as a dictionary, or an error dict if not found.

    Side Effects:
        Read-only.
    """
    try:
        with get_db_connection(db_path) as conn:
            row = conn.execute(
                "SELECT * FROM tickets WHERE ticket_id = ?",
                (ticket_id,)
            ).fetchone()

        if row is None:
            return {
                "ticket_id": ticket_id,
                "is_error": True,
                "error_message": f"Ticket '{ticket_id}' not found."
            }

        ticket_record = dict(row)
        ticket_record["is_error"] = False
        return ticket_record

    except Exception as db_read_error:
        logger.error(f"Failed to fetch ticket {ticket_id}: {str(db_read_error)}", exc_info=True)
        return {
            "ticket_id": ticket_id,
            "is_error": True,
            "error_message": str(db_read_error)
        }


def list_tickets(
    status_filter: str | None = None,
    severity_filter: str | None = None,
    db_path: str | None = None
) -> Dict[str, Any]:
    """
    Fetches all tickets with optional status and/or severity filters.

    Args:
        status_filter (str | None): Optional status to filter by (e.g. 'OPEN', 'ESCALATED').
        severity_filter (str | None): Optional severity to filter by (e.g. 'HIGH', 'CRITICAL').
        db_path (str): Optional override for the SQLite database path.

    Returns:
        Dict[str, Any]: A dict containing "tickets" (list of dicts) and "is_error" flag.

    Side Effects:
        Read-only.
    """
    base_query = "SELECT * FROM tickets"
    filters: list[str] = []
    params: list[str] = []

    if status_filter:
        filters.append("status = ?")
        params.append(status_filter.upper())
    if severity_filter:
        filters.append("severity = ?")
        params.append(severity_filter.upper())

    if filters:
        base_query += " WHERE " + " AND ".join(filters)

    base_query += " ORDER BY created_at DESC"

    try:
        with get_db_connection(db_path) as conn:
            rows = conn.execute(base_query, params).fetchall()

        ticket_list = [dict(row) for row in rows]
        return {"tickets": ticket_list, "is_error": False}

    except Exception as db_list_error:
        logger.error(f"Failed to list tickets: {str(db_list_error)}", exc_info=True)
        return {"tickets": [], "is_error": True, "error_message": str(db_list_error)}
