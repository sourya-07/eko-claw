"""
This module owns the FastAPI server configuration and HTTP endpoints for the Eko Support Agent.
It exposes:
- POST /query: Submits a merchant request to the LangGraph execution loop and returns the outcome.
- GET /ticket/{ticket_id}: Retrieves the state and metadata of a specific ticket.
- GET /tickets: Queries the database of created tickets with status/severity filters.
- GET /logs/{ticket_id}: Pulls the JSON interaction audit trail file or DB record for a ticket.
- GET /health: Performs systems health check.
"""

import json
import logging
import os
import re
import sys
import time
from typing import Dict, Any, List
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query, status, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from dotenv import load_dotenv

from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

# Ensure environment variables are loaded
load_dotenv()

# Setup custom JSON log formatter
class JSONFormatter(logging.Formatter):
    def format(self, record):
        log_record = {
            "timestamp": self.formatTime(record, self.datefmt),
            "level": record.levelname,
            "module": record.module,
            "function": record.funcName,
            "message": record.getMessage()
        }
        if hasattr(record, "context") and isinstance(record.context, dict):
            log_record["context"] = record.context
        return json.dumps(log_record)

def setup_logging():
    app_env = os.getenv("APP_ENV", "production").lower()
    log_level = logging.DEBUG if app_env == "development" else logging.INFO
    
    root_logger = logging.getLogger()
    root_logger.setLevel(log_level)
    
    # Remove existing handlers
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)
        
    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(log_level)
    handler.setFormatter(JSONFormatter())
    root_logger.addHandler(handler)
    
    # Set noisy loggers to WARNING
    logging.getLogger("uvicorn").setLevel(logging.INFO)
    logging.getLogger("chromadb").setLevel(logging.WARNING)

# Initialize logging configuration immediately
setup_logging()
logger = logging.getLogger("eko_claw.api.main")

# Delayed imports to ensure database and retriever configurations use loaded variables
from src.db.database import initialize_database
from src.tools.tickets import get_ticket, list_tickets
from src.api.services import query_service, logs_service, health_service

def validate_environment():
    """
    Validates required environment configurations on startup.
    Exits the process with a clear error if constraints are violated.
    """
    required_vars = [
        "GOOGLE_API_KEY",
        "SQLITE_DB_PATH",
        "CHROMA_PERSIST_DIR",
        "LOG_DIR",
        "CONFIDENCE_HIGH_THRESHOLD",
        "CONFIDENCE_LOW_THRESHOLD",
        "APP_ENV"
    ]
    missing = [v for v in required_vars if not os.getenv(v)]
    if missing:
        err_msg = f"CRITICAL Startup Failure: Missing environment variables: {', '.join(missing)}"
        logger.critical(err_msg)
        sys.exit(err_msg)
        
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key or len(api_key) < 10:
        err_msg = "CRITICAL Startup Failure: GOOGLE_API_KEY is not a valid format."
        logger.critical(err_msg)
        sys.exit(err_msg)
        
    # Verify directories are creatable/writable
    for path_var, path_val in [
        ("SQLITE_DB_PATH", os.getenv("SQLITE_DB_PATH")),
        ("CHROMA_PERSIST_DIR", os.getenv("CHROMA_PERSIST_DIR")),
        ("LOG_DIR", os.getenv("LOG_DIR"))
    ]:
        if path_val:
            dir_to_make = os.path.dirname(path_val) if path_var == "SQLITE_DB_PATH" else path_val
            if dir_to_make and not os.path.exists(dir_to_make):
                try:
                    os.makedirs(dir_to_make, exist_ok=True)
                except Exception as e:
                    err_msg = f"CRITICAL Startup Failure: Path for {path_var} ({dir_to_make}) cannot be created: {e}"
                    logger.critical(err_msg)
                    sys.exit(err_msg)

@asynccontextmanager
async def lifespan(app: FastAPI):
    # 1. Environment validation
    logger.info("Performing startup environment validation...")
    validate_environment()
    
    # 2. Database schemas setup
    logger.info("Initializing database schemas...")
    initialize_database()
    
    # 3. Vector database ingestion
    logger.info("Ingesting knowledge documents into RAG vector store...")
    from src.rag.pipeline import ingest_knowledge_base
    try:
        ingest_knowledge_base()
    except Exception as e:
        logger.error(f"Failed to ingest knowledge base on startup: {e}", exc_info=True)
        # We do not crash the API server if ingestion fails transiently
        
    logger.info("FastAPI Application Startup phase complete.")
    yield
    
    # 4. Graceful shutdown
    logger.info("SIGTERM/SIGINT received. Initiating graceful shutdown...")
    from src.db.database import get_pool
    try:
        pool = get_pool()
        pool.close_all()
        logger.info("Successfully closed all database connection pools.")
    except Exception as e:
        logger.error(f"Error closing SQLite pool: {e}", exc_info=True)
    logger.info("Server shutdown completed.")

# Initialize the main FastAPI application with lifespan context manager
app = FastAPI(
    title="Eko Autonomous Support Agent API (eko_claw)",
    description="Production-grade API for automated customer operations, DMT/UPI troubleshooting, and ticketing.",
    version="1.0.0",
    lifespan=lifespan
)

# Initialize slowapi limiter
limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# CORS middleware for development integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Structured request logging middleware
@app.middleware("http")
async def log_requests(request: Request, call_next):
    start_time = time.perf_counter()
    response = await call_next(request)
    duration_ms = round((time.perf_counter() - start_time) * 1000, 2)
    logger.info(
        f"HTTP Request: {request.method} {request.url.path} - Status: {response.status_code} - Duration: {duration_ms}ms",
        extra={
            "context": {
                "method": request.method,
                "path": request.url.path,
                "status": response.status_code,
                "duration_ms": duration_ms
            }
        }
    )
    return response

class QueryRequest(BaseModel):
    query: str = Field(
        ...,
        description="The customer support question or transactional issue description."
    )

class QueryResponse(BaseModel):
    query: str
    intent: str
    severity: str
    outcome: str
    confidence_score: float
    response: str | None
    ticket_id: str | None
    escalated: bool
    escalation_note: str | None
    tools_used: List[str]
    processing_time_ms: float

@app.post(
    "/query",
    response_model=QueryResponse,
    status_code=status.HTTP_200_OK,
    summary="Submit a customer support query",
    description="Processes the support query through the ReAct LangGraph agent workflow to respond or ticket."
)
@limiter.limit("10/minute")
def process_query(request: Request, payload: QueryRequest) -> QueryResponse:
    # 1. Clean and validate query length after stripping whitespace
    query = payload.query.strip()
    if len(query) < 3 or len(query) > 2000:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Query length must be between 3 and 2000 characters after stripping whitespace."
        )
        
    # 2. Reject queries that only contain special characters/punctuation
    if not re.search(r'[a-zA-Z0-9]', query):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Query cannot consist solely of special characters/symbols."
        )

    logger.info(f"Query API endpoint hit with snippet: '{query[:60]}...'")
    
    result = query_service(query)
    return QueryResponse(**result)


@app.get(
    "/ticket/{ticket_id}",
    status_code=status.HTTP_200_OK,
    summary="Retrieve support ticket details",
    description="Queries the SQLite tickets table for details about a specific ticket by ticket ID."
)
def fetch_ticket(ticket_id: str) -> Dict[str, Any]:
    logger.info(f"Ticket lookup API endpoint hit for: {ticket_id}")
    result = get_ticket(ticket_id)
    if result.get("is_error"):
        if "not found" in result.get("error_message", "").lower():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=result.get("error_message")
            )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=result.get("error_message")
        )
    return result


@app.get(
    "/tickets",
    status_code=status.HTTP_200_OK,
    summary="List all support tickets",
    description="Lists support tickets with optional filtering by status and operational risk severity."
)
def fetch_tickets(
    status_filter: str | None = Query(
        None,
        alias="status",
        description="Filter by ticket status"
    ),
    severity_filter: str | None = Query(
        None,
        alias="severity",
        description="Filter by severity level"
    )
) -> List[Dict[str, Any]]:
    logger.info(f"List tickets API hit | Filter status: {status_filter} | Filter severity: {severity_filter}")
    result = list_tickets(status_filter=status_filter, severity_filter=severity_filter)
    if result.get("is_error"):
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=result.get("error_message", "Failed to retrieve tickets list.")
        )
    return result.get("tickets", [])


@app.get(
    "/logs/{ticket_id}",
    status_code=status.HTTP_200_OK,
    summary="Get interaction audit log",
    description="Loads the comprehensive JSON interaction log file or DB record generated for a ticket."
)
def fetch_interaction_log(ticket_id: str) -> Dict[str, Any]:
    logger.info(f"Interaction log request for ticket: {ticket_id}")
    return logs_service(ticket_id)


@app.get(
    "/health",
    status_code=status.HTTP_200_OK,
    summary="Perform systems health check",
    description="Verifies the operational status of database connection and filesystem logging permissions."
)
def health_check() -> Dict[str, Any]:
    return health_service()
