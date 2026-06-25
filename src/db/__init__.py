"""
Database package initialization exposing DB connection handlers and schemas.
"""

from src.db.database import initialize_database, get_db_connection, DEFAULT_DB_PATH

__all__ = [
    "initialize_database",
    "get_db_connection",
    "DEFAULT_DB_PATH",
]
