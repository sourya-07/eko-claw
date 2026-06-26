"""
This module owns the escalation tool — the last line of autonomous defense before
a human ops lead takes over. It generates a structured escalation payload derived
from Eko's severity-to-role matrix, updates the ticket in SQLite, and writes an
escalation event file to logs/ for auditability.
It does NOT own ticket creation, interaction logging, or the LangGraph routing decisions.
"""

import json
import logging
import os
from datetime import datetime, timezone
from typing import Dict, Any

from src.db.database import get_db_connection
from src.tools.tickets import update_ticket

from dotenv import load_dotenv

# Load environment configurations
load_dotenv()

logger = logging.getLogger("eko_claw.tools.escalation")

# Filesystem path for structured escalation event logs
DEFAULT_LOGS_DIR = os.getenv(
    "LOG_DIR",
    os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "logs"
    )
)

# Eko escalation matrix — maps severity to the responsible ops role and their SLA.
# These roles match escalation_matrix.md exactly. Keeping them here as a lookup table
# avoids parsing the markdown at runtime and makes the contract explicit in code.
ESCALATION_MATRIX: Dict[str, Dict[str, str]] = {
    "LOW": {
        "assigned_to": "Support Staff",
        "expected_response_time": "24 hours",
        "escalation_channel": "support@eko.co.in"
    },
    "MEDIUM": {
        "assigned_to": "Operations Team Lead",
        "expected_response_time": "4 hours",
        "escalation_channel": "ops@eko.co.in"
    },
    "HIGH": {
        "assigned_to": "Senior Operations Manager",
        "expected_response_time": "2 hours",
        "escalation_channel": "ops-lead@eko.co.in"
    },
    "CRITICAL": {
        "assigned_to": "Head of Operations",
        "expected_response_time": "30 minutes",
        "escalation_channel": "nodalofficer@eko.co.in"
    }
}


def _write_escalation_event_log(
    escalation_payload: Dict[str, Any],
    logs_dir: str
) -> None:
    """
    Writes the escalation event payload to a timestamped JSON file in logs/.
    This file acts as an audit trail even if the database update fails.

    Args:
        escalation_payload: The full structured escalation dictionary.
        logs_dir: Directory to write the log file into.
    """
    os.makedirs(logs_dir, exist_ok=True)

    timestamp_compact = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    ticket_id = escalation_payload.get("ticket_id", "unknown")
    log_filename = f"escalation_{timestamp_compact}_{ticket_id}.json"
    log_file_path = os.path.join(logs_dir, log_filename)

    with open(log_file_path, "w", encoding="utf-8") as log_file:
        json.dump(escalation_payload, log_file, indent=2, ensure_ascii=False)

    logger.info(f"Escalation event written to: {log_file_path}")


def escalate_issue(
    ticket_id: str,
    reason: str,
    severity: str,
    db_path: str | None = None,
    logs_dir: str | None = None
) -> Dict[str, Any]:
    """
    Escalates an existing support ticket to the appropriate Eko operations role based on severity.
    Generates a structured escalation note, updates the ticket status to ESCALATED in SQLite,
    and writes an escalation event file to the logs/ directory for audit compliance.

    CRITICAL and HIGH escalations bypass the standard support queue and go directly
    to the Senior Ops Analyst or Compliance Lead — these are not queued tickets.

    Args:
        ticket_id (str): The Eko ticket ID to escalate (e.g. EKO-2026-0003).
        reason (str): A concise explanation of why this ticket is being escalated.
            Should include confidence score context and intent classification.
        severity (str): Severity level — LOW, MEDIUM, HIGH, or CRITICAL.
        db_path (str): Optional override for the SQLite database path.
        logs_dir (str): Optional override for the logs directory path.

    Returns:
        Dict[str, Any]: Structured escalation payload containing:
            - ticket_id, severity, reason, assigned_to, expected_response_time,
              escalation_channel, escalated_at, escalation_note (formatted string),
              is_error (bool), escalation_failed (bool, only on partial failures).

    Side Effects:
        - Writes to the SQLite tickets table (status → ESCALATED).
        - Writes an escalation event JSON file to logs/.

    When it should NOT be called:
        - Do NOT call without a valid ticket_id — escalation requires an existing ticket record.
        - Do NOT call for LOW severity queries with confidence >= 0.5 — use ticket_node instead.
        - Do NOT call more than once per ticket — check state.escalated before calling.
    """
    if not ticket_id:
        logger.error("escalate_issue called with empty ticket_id.")
        return {
            "ticket_id": None,
            "is_error": True,
            "escalation_failed": True,
            "error_message": "ticket_id is required for escalation."
        }

    if db_path is None:
        db_path = os.getenv("SQLITE_DB_PATH", "eko_support.db")
    if logs_dir is None:
        logs_dir = os.getenv("LOG_DIR", "logs")

    severity_upper = severity.upper()
    matrix_entry = ESCALATION_MATRIX.get(severity_upper, ESCALATION_MATRIX["HIGH"])
    escalated_at = datetime.now(timezone.utc).isoformat()

    # Build the human-readable escalation note that will be stored on the ticket
    escalation_note_text = (
        f"[ESCALATED at {escalated_at}]\n"
        f"Severity: {severity_upper}\n"
        f"Reason: {reason}\n"
        f"Assigned to: {matrix_entry['assigned_to']}\n"
        f"Expected response: {matrix_entry['expected_response_time']}\n"
        f"Contact: {matrix_entry['escalation_channel']}"
    )

    escalation_payload: Dict[str, Any] = {
        "ticket_id": ticket_id,
        "severity": severity_upper,
        "reason": reason,
        "assigned_to": matrix_entry["assigned_to"],
        "expected_response_time": matrix_entry["expected_response_time"],
        "escalation_channel": matrix_entry["escalation_channel"],
        "escalated_at": escalated_at,
        "escalation_note": escalation_note_text,
        "is_error": False,
        "escalation_failed": False
    }

    # Write the escalation event to disk first — if the DB update fails, we still have the audit log
    try:
        _write_escalation_event_log(escalation_payload, logs_dir)
    except Exception as log_write_error:
        # Don't abort the escalation just because the log file failed — DB update is more important
        logger.error(
            f"Failed to write escalation event log for {ticket_id}: {str(log_write_error)}",
            exc_info=True
        )

    # Update the ticket status to ESCALATED in SQLite
    ticket_update_record = update_ticket(
        ticket_id=ticket_id,
        status="ESCALATED",
        notes=escalation_note_text,
        db_path=db_path
    )

    if ticket_update_record.get("is_error"):
        logger.error(
            f"DB update to ESCALATED failed for {ticket_id}. "
            "Escalation payload was logged to filesystem but DB is inconsistent."
        )
        # Signal a partial failure — ticket was not updated but escalation was logged
        escalation_payload["escalation_failed"] = True
        escalation_payload["is_error"] = False  # The escalation itself succeeded, DB write failed
        escalation_payload["error_message"] = ticket_update_record.get("error_message", "DB update failed.")
        return escalation_payload

    logger.info(
        f"Ticket {ticket_id} escalated to: {matrix_entry['assigned_to']} "
        f"| SLA: {matrix_entry['expected_response_time']}"
    )
    return escalation_payload
