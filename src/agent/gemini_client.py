"""
Centralized Gemini client manager.
This module configures the Google Gemini API client once and caches GenerativeModel instances
by model name and system instructions to avoid multiple client allocations and speed up response times.
"""

import os
import logging
import threading
import google.generativeai as genai

logger = logging.getLogger("eko_claw.agent.gemini_client")

# Thread lock for thread-safe model creation and configuration
_gemini_lock = threading.Lock()
_is_configured = False
_models = {}


def configure_gemini() -> bool:
    """
    Thread-safely configures the google-generativeai SDK with the loaded API key.
    Prioritizes GOOGLE_API_KEY then falls back to GEMINI_API_KEY.
    """
    global _is_configured
    if _is_configured:
        return True

    with _gemini_lock:
        if _is_configured:
            return True

        api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        if not api_key:
            logger.warning("Neither GOOGLE_API_KEY nor GEMINI_API_KEY is configured in environment.")
            return False

        try:
            genai.configure(api_key=api_key)
            _is_configured = True
            logger.info("Successfully configured google-generativeai SDK.")
            return True
        except Exception as e:
            logger.error(f"Failed to configure google-generativeai SDK: {str(e)}", exc_info=True)
            return False


def get_gemini_model(
    model_name: str = "gemini-2.5-flash",
    system_instruction: str | None = None
) -> genai.GenerativeModel | None:
    """
    Retrieves or creates a cached GenerativeModel instance with the specified name and instructions.
    This function is thread-safe and reuse-optimized.
    """
    if not configure_gemini():
        return None

    cache_key = (model_name, system_instruction)
    with _gemini_lock:
        if cache_key not in _models:
            try:
                logger.info(f"Initializing new Gemini GenerativeModel instance for model: {model_name}")
                _models[cache_key] = genai.GenerativeModel(
                    model_name=model_name,
                    system_instruction=system_instruction
                )
            except Exception as e:
                logger.error(f"Failed to initialize GenerativeModel for '{model_name}': {str(e)}", exc_info=True)
                return None
        return _models[cache_key]
