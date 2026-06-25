# Eko Autonomous Support & Operations Agent: CLAW Specification
**System Codename:** eko_claw  
**Version:** 1.0.0  
**Owner:** Senior Agentic Architect  
**Status:** Approved for Production  

---

## 1. Executive Summary

Eko serves over 150,000 micro-entrepreneurs (local Kirana merchants, DMT hubs) across India. These merchants run on thin margins and minimal working capital. A single delayed transaction or a blocked KYC verification directly halts their business.

`eko_claw` is a production-grade Autonomous Customer Support & Operations Agent built to automate Domestic Money Transfer (DMT), UPI transaction dispute resolution, and partner operational support. It leverages a 7-node LangGraph workflow, local RAG retrieval, and the Gemini 2.5 API to resolve, ticket, or escalate merchant issues under strict SLAs.

---

## 2. System Architecture & Flow

The core of `eko_claw` is a deterministic state machine built on LangGraph using the **ReAct** pattern. The state updates are audited at each transition.

### 2.1 Graph Node Network (Mermaid Diagram)

```mermaid
graph TD
    START([START]) --> ClassifyNode[1. classify_node]
    ClassifyNode --> RetrieveNode[2. retrieve_node]
    RetrieveNode --> EvaluateNode[3. evaluate_node]
    
    EvaluateNode --> RouteChoice{Router Decisions}
    
    RouteChoice -- "Confidence >= 0.75 AND Severity LOW/MEDIUM" --> RespondNode[4. respond_node]
    RouteChoice -- "Confidence >= 0.5 AND < 0.75" --> TicketNode[5. ticket_node]
    RouteChoice -- "Confidence < 0.5 OR Severity HIGH/CRITICAL" --> EscalateNode[6. escalate_node]
    
    RespondNode --> LogNode[7. log_node]
    TicketNode --> LogNode
    EscalateNode --> LogNode
    
    LogNode --> END([END])
```

---

## 3. Operational Rule Engine

### 3.1 Severity Classifications
Risk levels are categorized into four operational tiers that determine response SLAs and assignments:

| Severity | Operational Trigger | Assigned Queue | SLA (Response) | SLA (Resolution) |
| :--- | :--- | :--- | :--- | :--- |
| **LOW** | FAQs, basic commission checks, simple status inquiries | Level 1 Customer Support Desk | 24 working hours | 48 working hours |
| **MEDIUM** | Standard KYC delays, single transaction delays | Level 2 Operations Associate | 4 working hours | 12 working hours |
| **HIGH** | Wallet balance discrepancy, distributor cash-out failures | Senior Operations Analyst | 1 hour | 4 working hours |
| **CRITICAL** | Suspected account breach, RBI compliance notices, double debits | Head of Operations / Compliance Lead | 15 minutes | 1 hour |

### 3.2 Routing & Transition Decisions
The `evaluate_node` acts as a verification switch. It matches the RAG confidence score and evaluates the retrieved context against the user query:

1. **Direct Response Path (`respond_node`)**:
   - Condition: RAG Confidence Score $\ge$ 0.75 **AND** Severity is `LOW` or `MEDIUM` **AND** Gemini evaluation judges context as sufficient.
   - Outcome: Synthesizes a response grounded strictly in the RAG chunks.
2. **Offline Ticketing Path (`ticket_node`)**:
   - Condition: RAG Confidence Score $\ge$ 0.5 and $<$ 0.75 **OR** Gemini evaluation flags context as insufficient.
   - Outcome: Automatically creates a ticket in the SQLite database and assigns it to the support queue based on severity.
3. **Escalation Path (`escalate_node`)**:
   - Condition: RAG Confidence Score $<$ 0.5 **OR** Severity is `HIGH` or `CRITICAL`.
   - Outcome: Dynamically drafts an operations summary using Gemini reasoning, registers a ticket, changes its status to `ESCALATED`, and issues alert payloads to on-call ops channels.

---

## 4. Database Schema

The agent uses a local SQLite database for transactional durability.

### 4.1 Tickets Table (`tickets`)
Tracks support tickets created for offline queues:
```sql
CREATE TABLE tickets (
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
```

### 4.2 Interactions Table (`interactions`)
Logs every customer query and outcome for observability:
```sql
CREATE TABLE interactions (
    interaction_id TEXT PRIMARY KEY,
    ticket_id TEXT,
    query TEXT NOT NULL,
    outcome TEXT NOT NULL CHECK(outcome IN ('ANSWERED', 'TICKETED', 'ESCALATED')),
    confidence_score REAL,
    tools_used TEXT, -- JSON array of tools executed
    response_given TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (ticket_id) REFERENCES tickets(ticket_id) ON DELETE SET NULL
);
```

---

## 5. API Interface Contract

### 5.1 POST `/query`
Processes user queries through the agent workflow.

* **Request Payload**:
```json
{
  "query": "I completed Aadhaar biometric KYC but my wallet limit is still low."
}
```

* **Response (Direct Answer)**:
```json
{
  "query": "I completed Aadhaar biometric KYC but my wallet limit is still low.",
  "intent": "KYC_ISSUE",
  "severity": "MEDIUM",
  "confidence_score": 0.85,
  "draft_response": "Merchant partners must undergo Aadhaar-based e-KYC to unlock full transactional limits. Since you completed Aadhaar biometric verification, updates are typically instant. However, if PAN verification name match is pending, manual onboarding reviews take up to 24 working hours.",
  "ticket_id": null,
  "escalated": false,
  "escalation_note": null,
  "errors": []
}
```

* **Response (Ticketed)**:
```json
{
  "query": "What is the cashout limit for silver tier partners in UP?",
  "intent": "PARTNER_QUERY",
  "severity": "LOW",
  "confidence_score": 0.62,
  "draft_response": null,
  "ticket_id": "EKO-2026-0042",
  "escalated": false,
  "escalation_note": null,
  "errors": []
}
```

### 5.2 GET `/ticket/{ticket_id}`
Returns details of a registered support ticket.

* **Response**:
```json
{
  "ticket_id": "EKO-2026-0042",
  "query": "What is the cashout limit for silver tier partners in UP?",
  "intent": "PARTNER_QUERY",
  "severity": "LOW",
  "status": "OPEN",
  "confidence_score": 0.62,
  "assigned_to": "Level 1 Customer Support Desk",
  "escalation_note": null,
  "created_at": "2026-06-26T12:00:00Z",
  "updated_at": "2026-06-26T12:00:00Z",
  "resolved_at": null,
  "is_error": false
}
```

### 5.3 GET `/logs/{ticket_id}`
Fetches the JSON interaction log containing full model thought traces and RAG metadata.

* **Response**:
```json
{
  "interaction_id": "88f26d60-5491-4159-a05d-0e0ad042a0db",
  "ticket_id": "EKO-2026-0042",
  "query": "What is the cashout limit for silver tier partners in UP?",
  "intent": "PARTNER_QUERY",
  "outcome": "TICKETED",
  "confidence_score": 0.62,
  "tools_used": ["classify_intent", "classify_severity", "search_knowledge_base", "evaluate_context_sufficiency", "create_ticket"],
  "response_given": null,
  "escalated": false,
  "escalation_note": null,
  "tool_calls_made": [
    {
      "tool": "classify_intent",
      "output": "PARTNER_QUERY"
    }
  ],
  "error_trace": [],
  "created_at": "2026-06-26T12:00:01Z"
}
```

---

## 6. Observability & Auditing

`eko_claw` implements a **dual-write logging strategy**:
1. **SQLite Database**: Inserts records into the `interactions` table for fast analytical queries and status dashboards.
2. **Local File System**: Writes raw JSON files containing full agent state variables, exception stack traces, and API responses directly to `logs/` directory named `interaction_{timestamp}_{ticket_id}.json`.

This guarantees that even if a database lock or crash occurs, a complete filesystem audit trail remains accessible to site reliability engineers.
