import os
import pytest
import logging

# Suppress noisy client-side traces during teardown
logging.getLogger("httpcore").setLevel(logging.WARNING)

# Set global isolated environment variables for testing before any modules are imported
os.environ["SQLITE_DB_PATH"] = "test_eko_support.db"
os.environ["CHROMA_PERSIST_DIR"] = "test_data/chroma_db"
os.environ["LOG_DIR"] = "test_logs"
os.environ["GOOGLE_API_KEY"] = "mock_api_key_test"
os.environ["GEMINI_API_KEY"] = "mock_api_key_test"
os.environ["CONFIDENCE_HIGH_THRESHOLD"] = "0.75"
os.environ["CONFIDENCE_LOW_THRESHOLD"] = "0.50"
os.environ["APP_ENV"] = "development"
os.environ["HOST"] = "127.0.0.1"
os.environ["PORT"] = "8000"
