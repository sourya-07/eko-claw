"""
This module owns the intent and severity classification tools.
It uses Google Gemini 2.5 Flash in standard mode to quickly categorize support
queries and determine their operational severity. It includes rule-based fallback
methods to handle Gemini API errors or connectivity issues.
It does NOT own ticket creation, RAG vector retrieval, or the LangGraph loop execution.
"""

import os
import logging
from google.generativeai.types import GenerationConfig
from dotenv import load_dotenv
from src.agent.gemini_client import get_gemini_model

logger = logging.getLogger("eko_claw.tools.classifier")

# Load environment configurations
load_dotenv()

# Standard configuration for fast classification (no reasoning/thinking required)
STANDARD_CONFIG = GenerationConfig(
    temperature=0.1,
    max_output_tokens=32,  # Classification results are short strings
)



def fallback_classify_intent(query: str) -> str:
    """
    Fallback classifier using keyword matching when the Gemini API is unavailable.
    
    Args:
        query: The customer support query string.
        
    Returns:
        str: Categorized intent (e.g. PAYMENT_ISSUE, KYC_ISSUE, etc.).
    """
    query_lower = query.lower()
    
    # Check for escalation triggers
    if any(word in query_lower for word in ["legal", "police", "court", "rbi", "ombudsman", "compliance", "regulatory"]):
        return "ESCALATION_REQUIRED"
        
    # Check for disputes and fraud
    if any(word in query_lower for word in ["fraud", "unauthorized", "hacked", "stolen", "dispute", "scam"]):
        return "TRANSACTION_DISPUTE"
        
    # Check for payment/reversal issues
    if any(word in query_lower for word in ["payment", "transaction", "upi", "fail", "failed", "debit", "refund", "imps", "neft", "status", "reversal", "timeout"]):
        return "PAYMENT_ISSUE"
        
    # Check for KYC issues
    if any(word in query_lower for word in ["kyc", "aadhaar", "pan", "biometric", "video kyc", "reject", "re-kyc", "verify", "document"]):
        return "KYC_ISSUE"
        
    # Check for partner operational queries
    if any(word in query_lower for word in ["commission", "payout", "partner", "tier", "distributor", "onboard", "suspension", "reactivate", "gst"]):
        return "PARTNER_QUERY"
        
    return "GENERAL_INQUIRY"


def fallback_classify_severity(query: str, intent: str) -> str:
    """
    Fallback severity classifier using keyword matching and intent mapping when the Gemini API is unavailable.
    
    Args:
        query: The customer support query string.
        intent: The pre-classified intent category.
        
    Returns:
        str: Severity level (LOW, MEDIUM, HIGH, CRITICAL).
    """
    query_lower = query.lower()
    
    # Regulatory, legal or extreme compliance issues are Critical
    if intent == "ESCALATION_REQUIRED" or any(word in query_lower for word in ["rbi", "police", "lawyer", "court"]):
        return "CRITICAL"
        
    # Large transaction amounts or fraud claims
    if intent == "TRANSACTION_DISPUTE" or any(word in query_lower for word in ["fraud", "unauthorized", "stolen"]):
        return "CRITICAL"
        
    # Check for high financial amounts or general high urgency
    if any(word in query_lower for word in ["urgent", "escalate", "distributor", "outage", "system down"]):
        return "HIGH"
        
    # Moderate issues like KYC processing delay or single transaction checks
    if intent in ["PAYMENT_ISSUE", "KYC_ISSUE"]:
        return "MEDIUM"
        
    return "LOW"


def classify_intent(query: str) -> str:
    """
    Classifies the user query into one of the designated categories using Google Gemini.
    If the API call fails, defaults to a rule-based keyword match.
    
    Valid intents:
    - PAYMENT_ISSUE
    - KYC_ISSUE
    - PARTNER_QUERY
    - TRANSACTION_DISPUTE
    - GENERAL_INQUIRY
    - ESCALATION_REQUIRED
    
    Args:
        query: The customer query text.
        
    Returns:
        str: One of the valid intent labels.
    """
    valid_intents = {
        "PAYMENT_ISSUE",
        "KYC_ISSUE",
        "PARTNER_QUERY",
        "TRANSACTION_DISPUTE",
        "GENERAL_INQUIRY",
        "ESCALATION_REQUIRED"
    }
    
    # Prompt instructing the model to behave as an intent classification routing switch
    prompt = (
        "You are an intent classification routing switch for Eko customer support.\n"
        "Categorize the following customer support query into EXACTLY one of these categories:\n"
        "- PAYMENT_ISSUE: Payment failures, UPI timeouts, refund delays, IMPS/NEFT transaction queries.\n"
        "- KYC_ISSUE: Aadhaar verification, PAN checks, Video KYC, Re-KYC compliance, document rejection.\n"
        "- PARTNER_QUERY: Commissions, payouts, tier levels (Bronze/Silver/Gold), suspension/reactivation.\n"
        "- TRANSACTION_DISPUTE: Fraud claims, unauthorized transactions, customer chargebacks.\n"
        "- ESCALATION_REQUIRED: Legal action threats, RBI compliance issues, regulatory notices.\n"
        "- GENERAL_INQUIRY: General information, business hours, Eko office location.\n\n"
        f"Query: \"{query}\"\n\n"
        "Return ONLY the category name. Do not include formatting, markdown, punctuation, or any explanation."
    )
    
    gemini_model = get_gemini_model("gemini-2.5-flash")
    if gemini_model is None:
        logger.warning("Gemini model not initialized. Using rule-based fallback for intent classification.")
        return fallback_classify_intent(query)
        
    try:
        response = gemini_model.generate_content(
            prompt,
            generation_config=STANDARD_CONFIG
        )
        cleaned_response = response.text.strip().upper()
        
        # Verify the classification is one of the supported intents
        if cleaned_response in valid_intents:
            logger.info(f"Gemini intent classification: {cleaned_response}")
            return cleaned_response
        else:
            logger.warning(f"Gemini returned invalid intent '{cleaned_response}'. Defaulting to rule-based fallback.")
            return fallback_classify_intent(query)
            
    except Exception as gemini_error:
        logger.error(
            f"Gemini API unreachable during intent classification: {str(gemini_error)}. "
            "Falling back to rule-based classification."
        )
        return fallback_classify_intent(query)


def classify_severity(query: str, intent: str) -> str:
    """
    Classifies the customer query's severity level into LOW, MEDIUM, HIGH, or CRITICAL.
    High-risk indicators (fraud, legal threats, RBI issues) default to HIGH or CRITICAL.
    If the API call fails, defaults to rule-based keyword mapping.
    
    Args:
        query: The customer support query text.
        intent: The pre-classified intent category.
        
    Returns:
        str: One of 'LOW', 'MEDIUM', 'HIGH', 'CRITICAL'.
    """
    valid_severities = {"LOW", "MEDIUM", "HIGH", "CRITICAL"}
    
    prompt = (
        "You are an operational risk and severity assessment agent for Eko support.\n"
        "Classify the severity of the customer query into one of: LOW, MEDIUM, HIGH, CRITICAL.\n\n"
        "Severity Guidelines:\n"
        "- CRITICAL: Allegations of fraud, unauthorized transactions, legal/police threats, RBI compliance notices.\n"
        "- HIGH: Disputes involving > ₹25,000, distributor cash-out failures, multi-merchant/gateway outages.\n"
        "- MEDIUM: Standard individual transaction delays, single KYC status delays, commission disputes.\n"
        "- LOW: General questions, address changes, commission slab queries.\n\n"
        f"Query: \"{query}\"\n"
        f"Intent: {intent}\n\n"
        "Return ONLY the severity level name (LOW, MEDIUM, HIGH, or CRITICAL) without punctuation or markdown."
    )
    
    gemini_model = get_gemini_model("gemini-2.5-flash")
    if gemini_model is None:
        logger.warning("Gemini model not initialized. Using rule-based fallback for severity classification.")
        try:
            return fallback_classify_severity(query, intent)
        except Exception:
            return "MEDIUM"
        
    try:
        response = gemini_model.generate_content(
            prompt,
            generation_config=STANDARD_CONFIG
        )
        cleaned_response = response.text.strip().upper()
        
        if cleaned_response in valid_severities:
            logger.info(f"Gemini severity classification: {cleaned_response}")
            return cleaned_response
        else:
            logger.warning(f"Gemini returned invalid severity '{cleaned_response}'. Defaulting to rule-based fallback.")
            return fallback_classify_severity(query, intent)
            
    except Exception as gemini_error:
        logger.error(
            f"Gemini API unreachable during severity classification: {str(gemini_error)}. "
            "Falling back to rule-based classification."
        )
        try:
            return fallback_classify_severity(query, intent)
        except Exception:
            return "MEDIUM"
