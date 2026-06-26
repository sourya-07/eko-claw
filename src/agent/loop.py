"""
This module defines the core execution graph (LangGraph) for the eko_claw support agent.
It builds a ReAct-based flow comprising 7 distinct nodes:
1. classify_node: Categorizes intent and risk severity of the customer request.
2. retrieve_node: Queries ChromaDB to pull internal knowledge SOPs and policies.
3. evaluate_node: Employs Gemini to verify if the retrieved knowledge is sufficient.
4. respond_node: Synthesizes direct grounded response for low/medium risk and high confidence.
5. ticket_node: Automates support ticket creation in SQLite when context is insufficient.
6. escalate_node: Coordinates ticket creation and immediate escalation to on-call ops leads.
7. log_node: dual-persists the agent interaction payload to filesystem logs and database.

It does NOT own raw document indexing, database schema definitions, or API endpoints.
"""

import json
import logging
import os
import time
from typing import Dict, Any, Literal
from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv

# Ensure environment variables are loaded first
load_dotenv()

from src.agent.state import AgentState
from src.agent.prompts import EVALUATE_SYSTEM_PROMPT, RESPOND_SYSTEM_PROMPT, ESCALATE_SYSTEM_PROMPT
from src.tools.classifier import classify_intent, classify_severity
from src.tools.knowledge import search_knowledge_base
from src.tools.tickets import create_ticket
from src.tools.escalation import escalate_issue
from src.tools.logger import log_interaction
from src.agent.gemini_client import get_gemini_model

logger = logging.getLogger("eko_claw.agent.loop")

# Dynamic RAG confidence thresholds configured from environment variables
CONFIDENCE_HIGH_THRESHOLD = float(os.getenv("CONFIDENCE_HIGH_THRESHOLD", "0.75"))
CONFIDENCE_LOW_THRESHOLD = float(os.getenv("CONFIDENCE_LOW_THRESHOLD", "0.50"))

import google.generativeai as genai

def _call_gemini(prompt: str, system_instruction: str | None = None, thinking: bool = False) -> str:
    """
    Internal helper to route LLM calls through the configured Google Gemini API client.
    Handles legacy google-generativeai SDK configuration constraints defensively.
    Implements production-grade retry logic with backoff for rate limits and timeouts.
    """
    model_name = "gemini-2.5-flash"
    max_retries = 3
    backoff = 1.0  # seconds initial backoff

    for attempt in range(max_retries + 1):
        try:
            # Enforce dynamic SDK configuration and fetch cached model
            model = get_gemini_model(model_name=model_name, system_instruction=system_instruction)
            if not model:
                logger.warning("Gemini model not initialized. LLM simulation returned empty string.")
                return ""

            config = genai.GenerationConfig(
                temperature=1.0 if thinking else 0.2,
            )
            
            response = model.generate_content(
                prompt,
                generation_config=config
            )
            return response.text.strip()
        except Exception as e:
            err_msg = str(e)
            is_rate_limit = "429" in err_msg or "ResourceExhausted" in err_msg
            is_timeout = "timeout" in err_msg.lower() or "deadline" in err_msg.lower()

            if is_rate_limit and attempt < max_retries:
                sleep_time = backoff * (2 ** attempt)
                logger.warning(f"Gemini API rate limited (429). Retrying in {sleep_time}s... (Attempt {attempt+1}/{max_retries})")
                time.sleep(sleep_time)
                continue

            if is_timeout and attempt == 0:
                logger.warning("Gemini API call timed out. Retrying once immediately...")
                continue

            logger.error(f"Gemini generation request failed after {attempt+1} attempts: {err_msg}", exc_info=True)
            raise e


def classify_node(state: AgentState) -> Dict[str, Any]:
    """
    Node 1: Evaluates user query to classify the core intent category and urgency severity.
    """
    logger.info("Executing node: classify_node")
    query = state.get("query", "")
    error_list = state.get("error_trace") or []
    
    try:
        intent = classify_intent(query)
        severity = classify_severity(query, intent)
    except Exception as e:
        logger.error(f"Failed in classify_node: {str(e)}", exc_info=True)
        intent = "GENERAL_INQUIRY"
        severity = "LOW"
        error_list = error_list + [f"classify_node exception: {str(e)}"]
        
    tool_calls = state.get("tool_calls_made") or []
    tool_calls = tool_calls + [
        {"tool": "classify_intent", "input": {"query": query}, "output": intent},
        {"tool": "classify_severity", "input": {"query": query, "intent": intent}, "output": severity}
    ]
    
    return {
        "intent": intent,
        "severity": severity,
        "tool_calls_made": tool_calls,
        "error_trace": error_list
    }


def retrieve_node(state: AgentState) -> Dict[str, Any]:
    """
    Node 2: Queries knowledge repository using vector similarity and computes a confidence score.
    """
    logger.info("Executing node: retrieve_node")
    query = state.get("query", "")
    error_list = state.get("error_trace") or []
    
    try:
        search_result = search_knowledge_base(query)
        chunks = search_result.get("retrieval_chunks", [])
        confidence = search_result.get("confidence_score", 0.0)
        is_error = search_result.get("is_error", False)
        
        if is_error:
            raise ValueError("search_knowledge_base returned error status.")
    except Exception as e:
        logger.error(f"Failed in retrieve_node: {str(e)}", exc_info=True)
        chunks = []
        confidence = 0.0
        error_list = error_list + [f"retrieve_node exception: {str(e)}"]
        
    tool_calls = state.get("tool_calls_made") or []
    tool_calls = tool_calls + [{
        "tool": "search_knowledge_base",
        "input": {"query": query},
        "output": {
            "retrieved_chunks_count": len(chunks),
            "confidence_score": confidence
        }
    }]
    
    return {
        "retrieval_chunks": chunks,
        "confidence_score": confidence,
        "tool_calls_made": tool_calls,
        "error_trace": error_list
    }


def evaluate_node(state: AgentState) -> Dict[str, Any]:
    """
    Node 3: Validates retrieved fact chunks using Gemini's thinking reasoning path.
    """
    logger.info("Executing node: evaluate_node")
    severity = state.get("severity", "LOW")
    tool_calls = state.get("tool_calls_made") or []
    error_list = state.get("error_trace") or []
    
    # We skip Gemini evaluation on High/Critical severity since they route straight to escalation
    if severity in {"HIGH", "CRITICAL"}:
        logger.info(f"Escaping LLM evaluation due to risk severity: {severity}")
        return {
            "tool_calls_made": tool_calls,
            "error_trace": error_list
        }
        
    query = state.get("query", "")
    intent = state.get("intent", "GENERAL_INQUIRY")
    chunks = state.get("retrieval_chunks") or []
    
    formatted_chunks = ""
    for index, chunk in enumerate(chunks, 1):
        source = chunk.get("metadata", {}).get("source", "unknown")
        content = chunk.get("content", "")
        formatted_chunks += f"--- Chunk {index} (Source: {source}) ---\n{content}\n\n"
        
    eval_prompt = (
        f"Customer Query: {query}\n"
        f"Intent: {intent}\n"
        f"Severity: {severity}\n"
        f"Retrieved Chunks:\n{formatted_chunks}"
    )
    
    is_sufficient = False
    reasoning = "Defaulting due to parse error."
    
    try:
        response_text = _call_gemini(
            prompt=eval_prompt,
            system_instruction=EVALUATE_SYSTEM_PROMPT,
            thinking=True
        )
        
        # Strip potential markdown formatting wraps
        cleaned_json = response_text.strip()
        if cleaned_json.startswith("```json"):
            cleaned_json = cleaned_json[7:]
        if cleaned_json.endswith("```"):
            cleaned_json = cleaned_json[:-3]
        cleaned_json = cleaned_json.strip()
        
        parsed_result = json.loads(cleaned_json)
        is_sufficient = bool(parsed_result.get("is_context_sufficient", False))
        reasoning = parsed_result.get("reasoning", "No reason provided.")
    except Exception as e:
        logger.error(f"Failed in evaluate_node LLM processing: {str(e)}", exc_info=True)
        # Fallback to confidence score threshold check
        is_sufficient = state.get("confidence_score", 0.0) >= CONFIDENCE_HIGH_THRESHOLD
        reasoning = f"Fallback enabled: LLM processing error: {str(e)}"
        error_list = error_list + [f"evaluate_node exception: {str(e)}"]
        
    tool_calls = tool_calls + [{
        "tool": "evaluate_context_sufficiency",
        "input": {
            "query": query,
            "confidence_score": state.get("confidence_score", 0.0)
        },
        "output": {
            "is_context_sufficient": is_sufficient,
            "reasoning": reasoning
        }
    }]
    
    return {
        "tool_calls_made": tool_calls,
        "error_trace": error_list
    }


def route_after_evaluation(state: AgentState) -> Literal["respond_node", "ticket_node", "escalate_node"]:
    """
    Determines next node routing based on risk level, confidence scores, and evaluations.
    """
    severity = state.get("severity", "LOW")
    confidence = state.get("confidence_score", 0.0)
    
    # 1. High risk concerns always escalate to human operations immediately
    if severity in {"HIGH", "CRITICAL"}:
        logger.info(f"Conditional Router: Severity is {severity} -> Routing to escalate_node")
        return "escalate_node"
        
    # 2. Complete vector mismatch indicates an unknown issue -> Escalate
    if confidence < CONFIDENCE_LOW_THRESHOLD:
        logger.info(f"Conditional Router: Confidence is {confidence:.4f} (< {CONFIDENCE_LOW_THRESHOLD}) -> Routing to escalate_node")
        return "escalate_node"
        
    # Retrieve sufficiency check result from evaluate_node
    is_sufficient = False
    for tool_call in reversed(state.get("tool_calls_made") or []):
        if tool_call.get("tool") == "evaluate_context_sufficiency":
            is_sufficient = tool_call.get("output", {}).get("is_context_sufficient", False)
            break
            
    # 3. High similarity + context validation matches -> Direct answer
    if confidence >= CONFIDENCE_HIGH_THRESHOLD and is_sufficient:
        logger.info(f"Conditional Router: Confidence is {confidence:.4f} and context is sufficient -> Routing to respond_node")
        return "respond_node"
        
    # 4. Moderate similarity or context gaps -> Create support ticket for offline ops desk
    logger.info(f"Conditional Router: Confidence is {confidence:.4f} and context sufficient is {is_sufficient} -> Routing to ticket_node")
    return "ticket_node"


def respond_node(state: AgentState) -> Dict[str, Any]:
    """
    Node 4: Generates automated draft responses grounded strictly in the retrieved context chunks.
    """
    logger.info("Executing node: respond_node")
    query = state.get("query", "")
    intent = state.get("intent", "GENERAL_INQUIRY")
    chunks = state.get("retrieval_chunks") or []
    error_list = state.get("error_trace") or []
    
    formatted_chunks = ""
    for idx, chunk in enumerate(chunks, 1):
        formatted_chunks += f"--- Chunk {idx} ---\n{chunk.get('content', '')}\n\n"
        
    respond_prompt = (
        f"Customer Query: {query}\n"
        f"Intent: {intent}\n"
        f"Retrieved Chunks:\n{formatted_chunks}"
    )
    
    try:
        draft = _call_gemini(
            prompt=respond_prompt,
            system_instruction=RESPOND_SYSTEM_PROMPT,
            thinking=False
        )
    except Exception as e:
        logger.error(f"Failed in respond_node: {str(e)}", exc_info=True)
        draft = "We are currently experiencing technical difficulties. Eko Operations has been alerted to review your request."
        error_list = error_list + [f"respond_node exception: {str(e)}"]
        
    tool_calls = state.get("tool_calls_made") or []
    tool_calls = tool_calls + [{
        "tool": "draft_response",
        "input": {"query": query},
        "output": draft
    }]
    
    return {
        "draft_response": draft,
        "tool_calls_made": tool_calls,
        "error_trace": error_list
    }


def ticket_node(state: AgentState) -> Dict[str, Any]:
    """
    Node 5: Registers a support ticket in SQLite to queue for Level 1/2 Support Desk review.
    """
    logger.info("Executing node: ticket_node")
    query = state.get("query", "")
    intent = state.get("intent", "GENERAL_INQUIRY")
    severity = state.get("severity", "LOW")
    chunks = state.get("retrieval_chunks") or []
    confidence = state.get("confidence_score", 0.0)
    error_list = state.get("error_trace") or []
    
    try:
        ticket_record = create_ticket(
            query=query,
            intent=intent,
            severity=severity,
            retrieval_chunks=chunks,
            confidence_score=confidence
        )
        ticket_id = ticket_record.get("ticket_id")
        if ticket_record.get("is_error"):
            raise ValueError(ticket_record.get("error_message", "Unknown db error"))
    except Exception as e:
        logger.error(f"Failed in ticket_node: {str(e)}", exc_info=True)
        ticket_id = None
        error_list = error_list + [f"ticket_node exception: {str(e)}"]
        ticket_record = {"is_error": True, "error_message": str(e)}
        
    tool_calls = state.get("tool_calls_made") or []
    tool_calls = tool_calls + [{
        "tool": "create_ticket",
        "input": {"query": query, "intent": intent, "severity": severity},
        "output": ticket_record
    }]
    
    return {
        "ticket_id": ticket_id,
        "tool_calls_made": tool_calls,
        "error_trace": error_list
    }


def escalate_node(state: AgentState) -> Dict[str, Any]:
    """
    Node 6: Ensures a ticket is created, drafts a structured escalation reason,
    and escalates the issue immediately to on-call ops analysts or compliance leads.
    """
    logger.info("Executing node: escalate_node")
    query = state.get("query", "")
    intent = state.get("intent", "GENERAL_INQUIRY")
    severity = state.get("severity", "HIGH")
    confidence = state.get("confidence_score", 0.0)
    error_list = state.get("error_trace") or []
    tool_calls = state.get("tool_calls_made") or []
    
    # 1. Guarantee ticket exists prior to escalating
    ticket_id = state.get("ticket_id")
    if not ticket_id:
        logger.info("No ticket_id found in state. Creating ticket prior to escalation.")
        try:
            ticket_record = create_ticket(
                query=query,
                intent=intent,
                severity=severity,
                retrieval_chunks=state.get("retrieval_chunks") or [],
                confidence_score=confidence
            )
            ticket_id = ticket_record.get("ticket_id")
            tool_calls = tool_calls + [{
                "tool": "create_ticket",
                "input": {"query": query, "intent": intent, "severity": severity},
                "output": ticket_record
            }]
            if ticket_record.get("is_error"):
                raise ValueError(ticket_record.get("error_message", "Ticket creation failed"))
        except Exception as e:
            logger.error(f"Escalation aborted because ticket creation failed: {str(e)}", exc_info=True)
            error_list = error_list + [f"escalate_node ticket creation failed: {str(e)}"]
            return {
                "tool_calls_made": tool_calls,
                "error_trace": error_list
            }
            
    # 2. Draft the escalation reason using Gemini reasoning
    escalate_prompt = (
        f"Customer Query: {query}\n"
        f"Intent: {intent}\n"
        f"Severity: {severity}\n"
        f"Confidence Score: {confidence}\n"
        f"Ticket ID: {ticket_id}\n"
    )
    
    try:
        reason = _call_gemini(
            prompt=escalate_prompt,
            system_instruction=ESCALATE_SYSTEM_PROMPT,
            thinking=True
        )
    except Exception as e:
        logger.error(f"Failed drafting escalation reason via Gemini: {str(e)}", exc_info=True)
        reason = f"Emergency automated escalation: high risk or similarity threshold violation. Intent: {intent}."
        error_list = error_list + [f"escalate_node LLM escalation prompt failure: {str(e)}"]
        
    # 3. Perform escalation action tool call
    try:
        escalation_record = escalate_issue(
            ticket_id=ticket_id,
            reason=reason,
            severity=severity
        )
        escalated_flag = not escalation_record.get("escalation_failed", False)
        escalation_note = escalation_record.get("escalation_note")
        if escalation_record.get("is_error"):
            raise ValueError(escalation_record.get("error_message", "Escalation tool error"))
    except Exception as e:
        logger.error(f"Failed in escalate_node escalation tool call: {str(e)}", exc_info=True)
        escalated_flag = False
        escalation_note = None
        error_list = error_list + [f"escalate_node tool call exception: {str(e)}"]
        escalation_record = {"is_error": True, "error_message": str(e)}
        
    tool_calls = tool_calls + [{
        "tool": "escalate_issue",
        "input": {"ticket_id": ticket_id, "reason": reason, "severity": severity},
        "output": escalation_record
    }]
    
    return {
        "ticket_id": ticket_id,
        "escalated": escalated_flag,
        "escalation_note": escalation_note,
        "tool_calls_made": tool_calls,
        "error_trace": error_list
    }


def log_node(state: AgentState) -> Dict[str, Any]:
    """
    Node 7: Terminal logging node. dual-persists interaction context logs.
    """
    logger.info("Executing node: log_node")
    error_list = state.get("error_trace") or []
    
    try:
        log_interaction(state)
    except Exception as e:
        logger.error(f"Failed in log_node: {str(e)}", exc_info=True)
        error_list = error_list + [f"log_node exception: {str(e)}"]
        
    return {
        "error_trace": error_list
    }


# Assemble the LangGraph StateGraph workflow structure
workflow = StateGraph(AgentState)

# Add processing nodes to the graph
workflow.add_node("classify_node", classify_node)
workflow.add_node("retrieve_node", retrieve_node)
workflow.add_node("evaluate_node", evaluate_node)
workflow.add_node("respond_node", respond_node)
workflow.add_node("ticket_node", ticket_node)
workflow.add_node("escalate_node", escalate_node)
workflow.add_node("log_node", log_node)

# Map edge connections
workflow.add_edge(START, "classify_node")
workflow.add_edge("classify_node", "retrieve_node")
workflow.add_edge("retrieve_node", "evaluate_node")

# Route conditionally from evaluation node
workflow.add_conditional_edges(
    "evaluate_node",
    route_after_evaluation,
    {
        "respond_node": "respond_node",
        "ticket_node": "ticket_node",
        "escalate_node": "escalate_node"
    }
)

# Connect endpoints to logging node
workflow.add_edge("respond_node", "log_node")
workflow.add_edge("ticket_node", "log_node")
workflow.add_edge("escalate_node", "log_node")
workflow.add_edge("log_node", END)

# Compile into executable app interface
app = workflow.compile()


def run_agent(query: str) -> dict:
    """
    Executes the compiled LangGraph workflow synchronously for the input query.
    
    Args:
        query: Customer support question or description of transaction issue.
        
    Returns:
        dict: The final AgentState as a plain Python dictionary.
    """
    initial_state = {
        "query": query,
        "intent": "GENERAL_INQUIRY",
        "severity": "LOW",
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
    return app.invoke(initial_state)

