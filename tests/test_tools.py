"""
Unit tests for Eko's support agent tools.
Tests cover:
1. Database schema initialization.
2. Ticketing lifecycle (creation, status update, fetch, and list).
3. Escalation workflow (payload structure, logs file creation, and status transitions).
4. Dual-persisted interaction logging (SQLite writes and JSON log filesystem check).
5. Classification fallbacks (pattern matching when Gemini API is unavailable).

It does NOT cover end-to-end graph state transitions (covered in test_agent.py).
"""

import json
import os
import sqlite3
from datetime import datetime, timezone
import pytest

from src.db.database import initialize_database, get_db_connection
from src.tools.tickets import create_ticket, update_ticket, get_ticket, list_tickets
from src.tools.escalation import escalate_issue, ESCALATION_MATRIX
from src.tools.logger import log_interaction, _build_interaction_record
from src.tools.classifier import fallback_classify_intent, fallback_classify_severity


@pytest.fixture
def temp_db(tmp_path) -> str:
    """
    Fixture to create a temporary isolated SQLite database file.
    """
    db_file = tmp_path / "test_eko_support.db"
    db_path = str(db_file)
    initialize_database(db_path)
    return db_path


@pytest.fixture
def temp_logs_dir(tmp_path) -> str:
    """
    Fixture to create a temporary isolated directory for JSON log files.
    """
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    return str(logs_dir)


def test_database_initialization(temp_db):
    """
    Verifies that database schema initialization constructs the correct tables with expected columns.
    """
    with get_db_connection(temp_db) as conn:
        # Check tickets table schema
        cursor = conn.execute("PRAGMA table_info(tickets);")
        columns = {row["name"]: row["type"] for row in cursor.fetchall()}
        assert "ticket_id" in columns
        assert "query" in columns
        assert "intent" in columns
        assert "severity" in columns
        assert "status" in columns
        assert "confidence_score" in columns
        assert "assigned_to" in columns
        assert "created_at" in columns
        
        # Check interactions table schema
        cursor = conn.execute("PRAGMA table_info(interactions);")
        columns = {row["name"]: row["type"] for row in cursor.fetchall()}
        assert "interaction_id" in columns
        assert "ticket_id" in columns
        assert "query" in columns
        assert "outcome" in columns
        assert "tools_used" in columns
        assert "response_given" in columns


def test_ticket_lifecycle(temp_db):
    """
    Verifies ticket creation, fetching, updating, and filtering options.
    """
    query = "Wallet balance failed to credit on DMT transaction"
    intent = "PAYMENT_ISSUE"
    severity = "HIGH"
    retrieval_chunks = [{"content": "DMT transfer SOP details", "metadata": {"source": "policies"}}]
    confidence = 0.85
    
    # 1. Test ticket creation
    ticket = create_ticket(
        query=query,
        intent=intent,
        severity=severity,
        retrieval_chunks=retrieval_chunks,
        confidence_score=confidence,
        db_path=temp_db
    )
    
    assert ticket["ticket_id"] is not None
    assert ticket["ticket_id"].startswith(f"EKO-{datetime.now(timezone.utc).year}-")
    assert ticket["query"] == query
    assert ticket["intent"] == intent
    assert ticket["severity"] == severity
    assert ticket["status"] == "OPEN"
    assert ticket["assigned_to"] == "Senior Operations Manager"  # High severity mapping
    assert ticket["is_error"] is False
    
    ticket_id = ticket["ticket_id"]
    
    # 2. Test get_ticket retrieval
    fetched = get_ticket(ticket_id, db_path=temp_db)
    assert fetched["ticket_id"] == ticket_id
    assert fetched["status"] == "OPEN"
    assert fetched["is_error"] is False
    
    # 3. Test update_ticket
    updated = update_ticket(
        ticket_id=ticket_id,
        status="IN_PROGRESS",
        notes="Investigating with bank gateway.",
        db_path=temp_db
    )
    assert updated["status"] == "IN_PROGRESS"
    assert "Investigating with bank gateway" in updated["escalation_note"]
    assert updated["is_error"] is False
    
    # 4. Test list_tickets with status and severity filters
    # First create another ticket to verify lists
    create_ticket(
        query="Biometric KYC rejected",
        intent="KYC_ISSUE",
        severity="MEDIUM",
        retrieval_chunks=[],
        confidence_score=0.90,
        db_path=temp_db
    )
    
    all_tickets = list_tickets(db_path=temp_db)
    assert len(all_tickets["tickets"]) == 2
    assert all_tickets["is_error"] is False
    
    medium_tickets = list_tickets(severity_filter="MEDIUM", db_path=temp_db)
    assert len(medium_tickets["tickets"]) == 1
    assert medium_tickets["tickets"][0]["intent"] == "KYC_ISSUE"
    
    in_progress_tickets = list_tickets(status_filter="IN_PROGRESS", db_path=temp_db)
    assert len(in_progress_tickets["tickets"]) == 1
    assert in_progress_tickets["tickets"][0]["ticket_id"] == ticket_id


def test_escalation_lifecycle(temp_db, temp_logs_dir):
    """
    Verifies that issue escalation updates database statuses, writes logs to disk,
    and applies correct assignments.
    """
    # 1. Setup - Create a ticket
    ticket = create_ticket(
        query="suspected account takeover",
        intent="TRANSACTION_DISPUTE",
        severity="CRITICAL",
        retrieval_chunks=[],
        confidence_score=0.45,
        db_path=temp_db
    )
    ticket_id = ticket["ticket_id"]
    
    # 2. Perform escalation
    reason = "suspected account takeover: confidence 0.45"
    escalation = escalate_issue(
        ticket_id=ticket_id,
        reason=reason,
        severity="CRITICAL",
        db_path=temp_db,
        logs_dir=temp_logs_dir
    )
    
    assert escalation["ticket_id"] == ticket_id
    assert escalation["severity"] == "CRITICAL"
    assert escalation["assigned_to"] == ESCALATION_MATRIX["CRITICAL"]["assigned_to"]
    assert escalation["expected_response_time"] == ESCALATION_MATRIX["CRITICAL"]["expected_response_time"]
    assert escalation["escalation_channel"] == ESCALATION_MATRIX["CRITICAL"]["escalation_channel"]
    assert escalation["is_error"] is False
    assert escalation["escalation_failed"] is False
    
    # 3. Check DB was updated to ESCALATED status
    updated_ticket = get_ticket(ticket_id, db_path=temp_db)
    assert updated_ticket["status"] == "ESCALATED"
    assert "CRITICAL" in updated_ticket["escalation_note"]
    
    # 4. Check filesystem log exists
    files = os.listdir(temp_logs_dir)
    assert len(files) == 1
    assert files[0].startswith("escalation_")
    assert files[0].endswith(f"_{ticket_id}.json")
    
    # Check log content
    with open(os.path.join(temp_logs_dir, files[0]), "r", encoding="utf-8") as log_file:
        log_data = json.load(log_file)
        assert log_data["ticket_id"] == ticket_id
        assert log_data["severity"] == "CRITICAL"
        assert log_data["reason"] == reason


def test_log_interaction(temp_db, temp_logs_dir):
    """
    Verifies interaction logging to SQLite and JSON output.
    """
    # Setup test mock AgentState shape
    mock_state = {
        "query": "Can I process DMT after bank hours?",
        "intent": "PAYMENT_ISSUE",
        "severity": "LOW",
        "retrieval_chunks": [{"content": "NEFT processed next working day after hours", "metadata": {"source": "payment_faqs"}}],
        "confidence_score": 0.88,
        "draft_response": "Yes, but NEFT is batch processed and clears on next business day.",
        "ticket_id": None,
        "escalated": False,
        "escalation_note": None,
        "tool_calls_made": [{"tool": "search_knowledge_base"}],
        "error_trace": []
    }
    
    # Trigger logging tool
    log_interaction(state=mock_state, db_path=temp_db, logs_dir=temp_logs_dir)
    
    # 1. Verify JSON file creation
    files = os.listdir(temp_logs_dir)
    assert len(files) == 1
    assert files[0].startswith("interaction_")
    assert files[0].endswith("_no_ticket.json")
    
    with open(os.path.join(temp_logs_dir, files[0]), "r", encoding="utf-8") as f:
        json_log = json.load(f)
        assert json_log["query"] == mock_state["query"]
        assert json_log["outcome"] == "ANSWERED"
        assert json_log["response_given"] == mock_state["draft_response"]
        
    # 2. Verify SQLite DB row creation
    with get_db_connection(temp_db) as conn:
        row = conn.execute("SELECT * FROM interactions;").fetchone()
        assert row is not None
        assert row["query"] == mock_state["query"]
        assert row["outcome"] == "ANSWERED"
        assert row["response_given"] == mock_state["draft_response"]


def test_fallback_classifiers():
    """
    Verifies keyword matches for intent and severity fallback routing logic.
    """
    # Intent fallback matching checks
    assert fallback_classify_intent("I want to sue Eko or go to RBI court") == "ESCALATION_REQUIRED"
    assert fallback_classify_intent("This is a fraud account hack dispute") == "TRANSACTION_DISPUTE"
    assert fallback_classify_intent("UPI transaction payout failed status") == "PAYMENT_ISSUE"
    assert fallback_classify_intent("How to complete biometric Aadhaar KYC verify") == "KYC_ISSUE"
    assert fallback_classify_intent("What is my distributor level commission payout?") == "PARTNER_QUERY"
    assert fallback_classify_intent("Eko business working hours contact") == "GENERAL_INQUIRY"
    
    # Severity fallback matching checks
    assert fallback_classify_severity("legal threat", "ESCALATION_REQUIRED") == "CRITICAL"
    assert fallback_classify_severity("fraud split transaction", "TRANSACTION_DISPUTE") == "CRITICAL"
    assert fallback_classify_severity("merchant wallet system down urgent", "PAYMENT_ISSUE") == "HIGH"
    assert fallback_classify_severity("failed UPI transaction", "PAYMENT_ISSUE") == "MEDIUM"
    assert fallback_classify_severity("KYC aadhaar reject", "KYC_ISSUE") == "MEDIUM"
    assert fallback_classify_severity("what is commission?", "PARTNER_QUERY") == "LOW"
