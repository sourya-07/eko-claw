"""
This module defines the central AgentState structure for our LangGraph workflow.
It serves as the single source of truth for variables passed and mutated across
the agent nodes during processing.

It does NOT own the runtime execution loop, business logic rules, or the CLI/API integration.
"""

from typing import TypedDict, List, Dict, Union


class AgentState(TypedDict):
    """
    TypedDict representing the state schema for the LangGraph agent.
    This schema dictates the keys that nodes in the graph can read, update, and pass along.
    
    Fields:
        query: The raw customer support query input.
        intent: The categorized intent (e.g., PAYMENT_ISSUE, KYC_ISSUE, etc.).
        severity: The classified operational severity (LOW, MEDIUM, HIGH, CRITICAL).
        retrieval_chunks: List of dictionary chunks retrieved from the knowledge base.
            Each dictionary contains metadata and text content (keys: text, score, source, etc.).
        confidence_score: The computed RAG confidence score from similarity search.
        draft_response: The draft agent response to return to the customer, if resolved.
        ticket_id: The unique SQLite tracking ID if a support ticket was generated.
        escalated: Boolean flag indicating if the query has been escalated to human ops.
        escalation_note: Descriptive context/reason for human handoff.
        tool_calls_made: Audit trail list of tool invocations made during this run.
            Each dictionary records the tool name, arguments, and outcomes.
        interaction_log: Final logging payload structured for SQLite and JSON logging.
        error_trace: Trace of caught exception messages to track node failure history.
    """
    query: str
    intent: str
    severity: str
    retrieval_chunks: List[Dict[str, Union[str, float]]]
    confidence_score: float
    draft_response: Union[str, None]
    ticket_id: Union[str, None]
    escalated: bool
    escalation_note: Union[str, None]
    tool_calls_made: List[Dict[str, Union[str, bool, float, None]]]
    interaction_log: Dict[str, Union[str, float, bool, List[str], None]]
    error_trace: List[str]
