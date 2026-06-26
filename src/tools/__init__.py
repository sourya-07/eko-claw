"""
Tools package initialization exposing the operational tool actions.
"""

from src.tools.classifier import classify_intent, classify_severity
from src.tools.knowledge import search_knowledge_base
from src.tools.tickets import create_ticket, update_ticket, get_ticket, list_tickets
from src.tools.escalation import escalate_issue
from src.tools.logger import log_interaction, log_untracked_interaction

__all__ = [
    "classify_intent",
    "classify_severity",
    "search_knowledge_base",
    "create_ticket",
    "update_ticket",
    "get_ticket",
    "list_tickets",
    "escalate_issue",
    "log_interaction",
    "log_untracked_interaction",
]
