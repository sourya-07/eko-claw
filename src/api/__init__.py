"""
API package initialization exposing the FastAPI application gateway.
"""

from src.api.main import app

__all__ = [
    "app",
]
