"""
This module owns the SQLite database initialization, schema definitions, and connection
pooling management for tracking Eko support tickets and agent interactions.
It implements a thread-safe connection pool (maximum 5 connections) and configures
SQLite in Write-Ahead Logging (WAL) mode for concurrent read/write optimization.

It does NOT own higher-level business logic, embedding processes, or LangGraph state evaluations.
"""

import sqlite3
import os
import queue
import threading
from typing import Generator
from contextlib import contextmanager
from dotenv import load_dotenv

# Ensure environment variables are loaded first
load_dotenv()

DEFAULT_DB_PATH = os.getenv("SQLITE_DB_PATH", "eko_support.db")


class SQLiteConnectionPool:
    """
    A thread-safe SQLite connection pool that manages a set of persistent database connections.
    Enforces foreign key checks and sets the WAL journal mode.
    """
    def __init__(self, db_path: str, max_connections: int = 5):
        self.db_path = db_path
        self.max_connections = max_connections
        self.pool = queue.Queue(max_connections)
        self.lock = threading.Lock()
        self.allocated = 0

    def get_connection(self) -> sqlite3.Connection:
        with self.lock:
            # Allocate new connection if we haven't reached the limit
            if self.pool.empty() and self.allocated < self.max_connections:
                conn = self._create_connection()
                self.allocated += 1
                return conn
        # Block until a connection is released back to the pool
        return self.pool.get(block=True)

    def release_connection(self, conn: sqlite3.Connection):
        self.pool.put(conn)

    def _create_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        # Enforce foreign key constraints
        conn.execute("PRAGMA foreign_keys = ON;")
        # Set journal mode to Write-Ahead Logging for concurrency
        conn.execute("PRAGMA journal_mode = WAL;")
        return conn

    def close_all(self):
        """
        Closes all connections in the pool. Used during graceful shutdown.
        """
        with self.lock:
            while not self.pool.empty():
                conn = self.pool.get()
                conn.close()
            self.allocated = 0


# Global pool instances mapped by db_path to support running tests on separate temp paths
_pools: dict[str, SQLiteConnectionPool] = {}
_pools_lock = threading.Lock()


def get_pool(db_path: str | None = None) -> SQLiteConnectionPool:
    """
    Retrieves or creates the SQLite connection pool for a specific database path.
    """
    if db_path is None:
        db_path = os.getenv("SQLITE_DB_PATH", "eko_support.db")
    global _pools
    with _pools_lock:
        if db_path not in _pools:
            db_dir = os.path.dirname(db_path)
            if db_dir and not os.path.exists(db_dir):
                os.makedirs(db_dir, exist_ok=True)
            _pools[db_path] = SQLiteConnectionPool(db_path, max_connections=5)
        return _pools[db_path]


@contextmanager
def get_db_connection(db_path: str | None = None) -> Generator[sqlite3.Connection, None, None]:
    """
    Context manager that yields an active SQLite connection from the connection pool.
    Automatically handles transactions (commit on success, rollback on error).
    
    Args:
        db_path: Path to the SQLite database file.
        
    Yields:
        sqlite3.Connection: A database connection from the pool.
    """
    if db_path is None:
        db_path = os.getenv("SQLITE_DB_PATH", "eko_support.db")
    pool = get_pool(db_path)
    connection = pool.get_connection()
    try:
        yield connection
        connection.commit()
    except Exception as connection_error:
        connection.rollback()
        raise connection_error
    finally:
        pool.release_connection(connection)


def initialize_database(db_path: str | None = None) -> None:
    """
    Initializes the SQLite database schemas for Eko ticket tracking and agent interaction logs.
    This creates the tables if they do not exist.
    
    Args:
        db_path: Path to the SQLite database file.
    """
    if db_path is None:
        db_path = os.getenv("SQLITE_DB_PATH", "eko_support.db")
    tickets_table_schema = """
    CREATE TABLE IF NOT EXISTS tickets (
        ticket_id TEXT PRIMARY KEY,
        query TEXT NOT NULL,
        intent TEXT NOT NULL,
        severity TEXT NOT NULL CHECK(severity IN ('LOW', 'MEDIUM', 'HIGH', 'CRITICAL')),
        status TEXT NOT NULL CHECK(status IN ('OPEN', 'IN_PROGRESS', 'ESCALATED', 'RESOLVED', 'CLOSED')),
        confidence_score REAL,
        assigned_to TEXT,
        escalation_note TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        resolved_at TEXT
    );
    """
    
    interactions_table_schema = """
    CREATE TABLE IF NOT EXISTS interactions (
        interaction_id TEXT PRIMARY KEY,
        ticket_id TEXT,
        query TEXT NOT NULL,
        outcome TEXT NOT NULL CHECK(outcome IN ('ANSWERED', 'TICKETED', 'ESCALATED')),
        confidence_score REAL,
        tools_used TEXT,
        response_given TEXT,
        created_at TEXT NOT NULL,
        FOREIGN KEY (ticket_id) REFERENCES tickets(ticket_id) ON DELETE SET NULL
    );
    """
    
    with get_db_connection(db_path) as conn:
        conn.execute(tickets_table_schema)
        conn.execute(interactions_table_schema)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_interactions_ticket_id ON interactions(ticket_id);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_tickets_status_severity ON tickets(status, severity);")
