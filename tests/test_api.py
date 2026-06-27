import os
import json
import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock

import src.db.database
import src.tools.tickets
import src.tools.logger
import src.tools.escalation
import src.rag.retriever
import src.rag.pipeline
import src.api.main
from src.api.main import app


@pytest.fixture
def setup_api_env(tmp_path, monkeypatch):
    """
    Setup fixture to isolate API SQLite database, logs, and disable rate limiting.
    """
    test_db = tmp_path / "test_api_support.db"
    test_logs = tmp_path / "logs"
    test_logs.mkdir(parents=True, exist_ok=True)
    test_chroma = tmp_path / "chroma"
    test_chroma.mkdir(parents=True, exist_ok=True)
    
    # Mock all required environment variables for validation
    monkeypatch.setenv("SQLITE_DB_PATH", str(test_db))
    monkeypatch.setenv("LOG_DIR", str(test_logs))
    monkeypatch.setenv("CHROMA_PERSIST_DIR", str(test_chroma))
    monkeypatch.setenv("GEMINI_API_KEY", "mock_api_key_test")
    monkeypatch.setenv("GOOGLE_API_KEY", "mock_api_key_test")
    monkeypatch.setenv("CONFIDENCE_HIGH_THRESHOLD", "0.75")
    monkeypatch.setenv("CONFIDENCE_LOW_THRESHOLD", "0.50")
    monkeypatch.setenv("APP_ENV", "production")
    
    # Initialize isolated database schema
    from src.db.database import initialize_database
    initialize_database(str(test_db))
    
    # Disable rate limits by default to avoid test interference
    app.state.limiter.enabled = False
    
    yield
    
    # Close connection pool and clean up
    try:
        from src.db.database import get_pool
        pool = get_pool(str(test_db))
        pool.close_all()
    except Exception:
        pass


@pytest.fixture
def client(setup_api_env):
    """
    FastAPI TestClient fixture triggering isolated lifespan context manager startup/shutdown.
    """
    with TestClient(app) as c:
        yield c


def test_api_health_check(client):
    """
    Verifies that the /health endpoint executes successfully.
    """
    with patch("google.generativeai.list_models") as mock_list_models:
        mock_list_models.return_value = []
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert data["sqlite"] == "ok"
        assert data["chromadb"] == "ok"
        assert data["gemini"] == "ok"


@patch("src.api.services.run_agent")
def test_api_query_answered(mock_run_agent, client):
    """
    Verifies successful POST /query direct response mapping.
    """
    mock_run_agent.return_value = {
        "query": "What is Eko wallet commission?",
        "intent": "PARTNER_QUERY",
        "severity": "LOW",
        "confidence_score": 0.85,
        "draft_response": "Standard distributor payout commission is 0.5% per DMT transaction.",
        "ticket_id": None,
        "escalated": False,
        "escalation_note": None,
        "tool_calls_made": [{"tool": "search_knowledge_base"}]
    }
    
    response = client.post("/query", json={"query": "What is Eko wallet commission?"})
    assert response.status_code == 200
    data = response.json()
    assert data["outcome"] == "ANSWERED"
    assert data["response"] == "Standard distributor payout commission is 0.5% per DMT transaction."
    assert data["ticket_id"] is None
    assert data["escalated"] is False
    assert "search_knowledge_base" in data["tools_used"]
    assert "processing_time_ms" in data


@patch("src.api.services.run_agent")
def test_api_query_ticketed(mock_run_agent, client):
    """
    Verifies POST /query ticketing flow and subsequent fetch/list endpoints.
    """
    ticket_id = "EKO-2026-9999"
    mock_run_agent.return_value = {
        "query": "My KYC document upload is failing with a server error.",
        "intent": "KYC_ISSUE",
        "severity": "MEDIUM",
        "confidence_score": 0.60,
        "draft_response": None,
        "ticket_id": ticket_id,
        "escalated": False,
        "escalation_note": None,
        "tool_calls_made": [{"tool": "create_ticket"}]
    }
    
    # 1. Trigger query resulting in a ticket
    response = client.post("/query", json={"query": "My KYC document upload is failing with a server error."})
    assert response.status_code == 200
    data = response.json()
    assert data["outcome"] == "TICKETED"
    assert data["ticket_id"] == ticket_id
    
    # Mock database record insertion directly with the mocked ticket ID
    from datetime import datetime, timezone
    now_iso = datetime.now(timezone.utc).isoformat()
    with src.db.database.get_db_connection() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO tickets
                (ticket_id, query, intent, severity, status, confidence_score,
                 assigned_to, created_at, updated_at)
            VALUES (?, ?, ?, ?, 'OPEN', ?, ?, ?, ?)
            """,
            (
                ticket_id,
                "My KYC document upload is failing with a server error.",
                "KYC_ISSUE",
                "MEDIUM",
                0.60,
                "Operations Team Lead",
                now_iso,
                now_iso
            )
        )
    
    # 2. Verify GET /ticket/{ticket_id} fetches correctly
    fetch_resp = client.get(f"/ticket/{ticket_id}")
    assert fetch_resp.status_code == 200
    ticket_data = fetch_resp.json()
    assert ticket_data["ticket_id"] == ticket_id
    assert ticket_data["status"] == "OPEN"
    assert ticket_data["assigned_to"] == "Operations Team Lead"

    # 3. Verify GET /tickets filters successfully
    list_resp = client.get("/tickets?status=OPEN&severity=MEDIUM")
    assert list_resp.status_code == 200
    tickets_list = list_resp.json()
    assert len(tickets_list) >= 1
    assert tickets_list[0]["ticket_id"] == ticket_id


def test_api_ticket_not_found(client):
    """
    Verifies retrieval failure of a missing ticket returns 404.
    """
    response = client.get("/ticket/EKO-2026-MISSING")
    assert response.status_code == 404
    assert "not found" in response.json()["detail"].lower()


def test_api_input_validation(client):
    """
    Verifies that invalid payloads are caught by input validation middleware.
    """
    # Test min length validation (less than 3 characters)
    resp_short = client.post("/query", json={"query": "ab"})
    assert resp_short.status_code == 422
    assert "length" in resp_short.json()["detail"].lower()
    
    # Test special characters only validation
    resp_symbols = client.post("/query", json={"query": "!!!@@@###$$$"})
    assert resp_symbols.status_code == 422
    assert "special characters" in resp_symbols.json()["detail"].lower()
    
    # Test max length validation (more than 2000 characters)
    resp_long = client.post("/query", json={"query": "a" * 2001})
    assert resp_long.status_code == 422
    assert "length" in resp_long.json()["detail"].lower()


def test_api_rate_limiting(client):
    """
    Verifies that rate limiting on POST /query responds with 429 after exceeding limit.
    """
    app.state.limiter.enabled = True
    
    # Reset limiter for TestClient remote address
    app.state.limiter.reset()
    
    # Mock agent call
    with patch("src.api.services.run_agent") as mock_run:
        mock_run.return_value = {
            "query": "Valid test query", "intent": "GENERAL_INQUIRY", "severity": "LOW",
            "confidence_score": 0.90, "draft_response": "Ok", "ticket_id": None,
            "escalated": False, "escalation_note": None, "tool_calls_made": []
        }
        
        # Fire 10 successful requests
        for _ in range(10):
            client.post("/query", json={"query": "Valid test query"})
            
        # The 11th request must be blocked by rate limiting with HTTP 429
        blocked_resp = client.post("/query", json={"query": "Valid test query"})
        assert blocked_resp.status_code == 429
        assert "Rate limit exceeded" in blocked_resp.json().get("error", "")
