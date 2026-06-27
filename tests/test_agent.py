"""
End-to-end integration tests for Eko's Autonomous Customer Support Agent graph.
These tests verify that the LangGraph workflow executes, classifies, retrieves,
evaluates, and branches correctly down the three target resolution paths:
1. Direct Response: low/medium risk + high confidence + sufficient context.
2. support Ticket Creation: low/medium risk + low/moderate confidence or insufficient context.
3. Operations Escalation: high/critical risk or extremely low confidence.

It uses mocks for external LLM API calls and overrides the database and log directories
for complete execution isolation.
"""

import os
import json
import pytest
from unittest.mock import patch, MagicMock

from src.agent.loop import app as agent_graph
import src.db.database
from src.db.database import get_db_connection


@pytest.fixture(autouse=True)
def setup_test_env(tmp_path, monkeypatch):
    """
    Setup fixture to configure isolated test SQLite database and logs directories.
    Runs automatically for every test in this module.
    """
    test_db = tmp_path / "test_eko_agent.db"
    test_logs = tmp_path / "logs"
    test_logs.mkdir(parents=True, exist_ok=True)
    
    # Force environment overrides
    monkeypatch.setenv("SQLITE_DB_PATH", str(test_db))
    monkeypatch.setenv("GEMINI_API_KEY", "mock_test_api_key")
    
    # Patch module constants to guarantee database isolation
    import src.db.database
    import src.tools.tickets
    import src.tools.escalation
    import src.tools.logger
    import src.agent.loop
    
    src.db.database.DEFAULT_DB_PATH = str(test_db)
    src.tools.tickets.DEFAULT_DB_PATH = str(test_db)
    src.tools.escalation.DEFAULT_DB_PATH = str(test_db)
    src.tools.logger.DEFAULT_DB_PATH = str(test_db)
    src.tools.logger.DEFAULT_LOGS_DIR = str(test_logs)
    # Reinitialize testing schema
    src.db.database.initialize_database(str(test_db))
    
    yield


@patch("src.agent.loop.classify_intent")
@patch("src.agent.loop.classify_severity")
@patch("src.agent.loop.search_knowledge_base")
@patch("src.agent.loop._call_gemini")
def test_agent_flow_direct_response(
    mock_call_gemini,
    mock_search_kb,
    mock_severity,
    mock_intent
):
    """
    End-to-end flow test: low risk query with high confidence matching SOP docs
    routes to respond_node, drafts answer, writes logs, and creates no ticket.
    """
    # 1. Configure Mocks
    mock_intent.return_value = "PAYMENT_ISSUE"
    mock_severity.return_value = "LOW"
    
    mock_search_kb.return_value = {
        "retrieval_chunks": [{"content": "UPI Technical decline: wait 15 mins", "metadata": {"source": "payment_faqs"}}],
        "confidence_score": 0.85,
        "is_error": False
    }
    
    # First call is evaluate_node (JSON), second call is respond_node (text)
    mock_call_gemini.side_effect = [
        '{"is_context_sufficient": true, "reasoning": "SOP matches UPI query."}',  # evaluate
        "We suggest waiting 15 minutes before retrying."                            # respond
    ]
    
    # 2. Invoke the agent graph
    initial_state = {
        "query": "My UPI payment failed but money debited",
        "intent": "",
        "severity": "",
        "retrieval_chunks": [],
        "confidence_score": 0.0,
        "draft_response": None,
        "ticket_id": None,
        "escalated": False,
        "escalation_note": None,
        "tool_calls_made": [],
        "interaction_log": {},
        "error_trace": []
    }
    
    final_state = agent_graph.invoke(initial_state)
    
    # 3. Assertions
    assert final_state["intent"] == "PAYMENT_ISSUE"
    assert final_state["severity"] == "LOW"
    assert final_state["confidence_score"] == 0.85
    assert final_state["draft_response"] == "We suggest waiting 15 minutes before retrying."
    assert final_state["ticket_id"] is None
    assert final_state["escalated"] is False
    assert len(final_state["error_trace"]) == 0
    
    # Check interaction log row in DB
    with get_db_connection() as conn:
        row = conn.execute("SELECT * FROM interactions WHERE query = ?;", (initial_state["query"],)).fetchone()
        assert row is not None
        assert row["outcome"] == "ANSWERED"
        assert row["query"] == "My UPI payment failed but money debited"
        assert row["response_given"] == "We suggest waiting 15 minutes before retrying."


@patch("src.agent.loop.classify_intent")
@patch("src.agent.loop.classify_severity")
@patch("src.agent.loop.search_knowledge_base")
@patch("src.agent.loop._call_gemini")
def test_agent_flow_ticket_on_insufficient_context(
    mock_call_gemini,
    mock_search_kb,
    mock_severity,
    mock_intent
):
    """
    End-to-end flow test: medium risk query with high confidence matching,
    but LLM evaluation judges context as insufficient. Routes to ticket_node,
    creates ticket, does not draft response, and does not escalate.
    """
    # 1. Configure Mocks
    mock_intent.return_value = "KYC_ISSUE"
    mock_severity.return_value = "MEDIUM"
    
    mock_search_kb.return_value = {
        "retrieval_chunks": [{"content": "Biometric Aadhaar setup details", "metadata": {"source": "kyc_sops"}}],
        "confidence_score": 0.80,
        "is_error": False
    }
    
    # evaluate_node returns insufficient context
    mock_call_gemini.return_value = '{"is_context_sufficient": false, "reasoning": "Missing Gold Tier limits information."}'
    
    # 2. Invoke the agent graph
    initial_state = {
        "query": "What are Gold Tier Aadhaar transaction limits?",
        "intent": "",
        "severity": "",
        "retrieval_chunks": [],
        "confidence_score": 0.0,
        "draft_response": None,
        "ticket_id": None,
        "escalated": False,
        "escalation_note": None,
        "tool_calls_made": [],
        "interaction_log": {},
        "error_trace": []
    }
    
    final_state = agent_graph.invoke(initial_state)
    
    # 3. Assertions
    assert final_state["intent"] == "KYC_ISSUE"
    assert final_state["severity"] == "MEDIUM"
    assert final_state["draft_response"] is None
    assert final_state["ticket_id"] is not None  # Ticket created
    assert final_state["escalated"] is False     # Not escalated yet (MEDIUM severity)
    
    # Check ticket row in DB
    with get_db_connection() as conn:
        ticket_row = conn.execute("SELECT * FROM tickets WHERE ticket_id = ?", (final_state["ticket_id"],)).fetchone()
        assert ticket_row is not None
        assert ticket_row["status"] == "OPEN"
        assert ticket_row["assigned_to"] == "Operations Team Lead"
        
        interaction_row = conn.execute("SELECT * FROM interactions WHERE query = ?;", (initial_state["query"],)).fetchone()
        assert interaction_row is not None
        assert interaction_row["outcome"] == "TICKETED"
        assert interaction_row["ticket_id"] == final_state["ticket_id"]


@patch("src.agent.loop.classify_intent")
@patch("src.agent.loop.classify_severity")
@patch("src.agent.loop.search_knowledge_base")
@patch("src.agent.loop._call_gemini")
def test_agent_flow_escalate_critical(
    mock_call_gemini,
    mock_search_kb,
    mock_severity,
    mock_intent
):
    """
    End-to-end flow test: CRITICAL severity query (regulatory or fraud issue)
    routes directly to escalate_node, bypassing RAG evaluation, creates ticket,
    drafts escalation reason, and flags escalated.
    """
    # 1. Configure Mocks
    mock_intent.return_value = "ESCALATION_REQUIRED"
    mock_severity.return_value = "CRITICAL"
    
    mock_search_kb.return_value = {
        "retrieval_chunks": [],
        "confidence_score": 0.10,
        "is_error": False
    }
    
    # evaluate_node is skipped, mock_call_gemini is only called in escalate_node to reason escalation
    mock_call_gemini.return_value = "Regulatory compliance threat detected: Merchant threatening RBI legal escalation."
    
    # 2. Invoke the agent graph
    initial_state = {
        "query": "I am filing a complaint with the RBI ombudsman court",
        "intent": "",
        "severity": "",
        "retrieval_chunks": [],
        "confidence_score": 0.0,
        "draft_response": None,
        "ticket_id": None,
        "escalated": False,
        "escalation_note": None,
        "tool_calls_made": [],
        "interaction_log": {},
        "error_trace": []
    }
    
    final_state = agent_graph.invoke(initial_state)
    
    # 3. Assertions
    assert final_state["intent"] == "ESCALATION_REQUIRED"
    assert final_state["severity"] == "CRITICAL"
    assert final_state["draft_response"] is None
    assert final_state["ticket_id"] is not None
    assert final_state["escalated"] is True
    assert "Regulatory compliance threat" in final_state["escalation_note"]
    
    # Check ticket row status updated to ESCALATED in DB
    with get_db_connection() as conn:
        ticket_row = conn.execute("SELECT * FROM tickets WHERE ticket_id = ?", (final_state["ticket_id"],)).fetchone()
        assert ticket_row is not None
        assert ticket_row["status"] == "ESCALATED"
        assert ticket_row["assigned_to"] == "Head of Operations"
        
        interaction_row = conn.execute("SELECT * FROM interactions WHERE query = ?;", (initial_state["query"],)).fetchone()
        assert interaction_row is not None
        assert interaction_row["outcome"] == "ESCALATED"
        assert interaction_row["ticket_id"] == final_state["ticket_id"]
