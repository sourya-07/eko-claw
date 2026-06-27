# Eko Support Operations Agent (eko_claw)

`eko_claw` is a production-grade Autonomous Customer Support & Operations Agent built for **Eko**—a fintech company offering embedded community micro-entrepreneur services across India.

The agent automates complex UPI transaction query resolution, Domestic Money Transfer (DMT) updates, and merchant onboarding checks. It employs a **LangGraph (ReAct)** workflow integrated with **Gemini 2.5 Flash** (standard and reasoning modes), **ChromaDB** local vector RAG search, **sentence-transformers**, and **FastAPI** endpoints.

---

## 1. Project Directory Layout

```text
eko-claw/
├── data/
│   ├── chroma_db/                  # Persisted local Chroma vector store
│   └── knowledge_base/             # Grounding document markdown files
│       ├── escalation_matrix.md
│       ├── kyc_sops.md
│       ├── partner_policies.md
│       └── payment_faqs.md
├── logs/                           # Filesystem JSON interaction audit logs
├── src/
│   ├── agent/
│   │   ├── __init__.py
│   │   ├── loop.py                 # Core LangGraph workflow definition
│   │   ├── prompts.py              # Grounded domain system prompts
│   │   └── state.py                # LangGraph TypedDict state schema
│   ├── api/
│   │   ├── __init__.py
│   │   └── main.py                 # FastAPI server configuration and endpoints
│   ├── db/
│   │   ├── __init__.py
│   │   └── database.py             # SQLite database schemas and connectors
│   ├── rag/
│   │   ├── __init__.py
│   │   ├── pipeline.py             # RAG ingestion (splitting and embedding)
│   │   └── retriever.py            # Similarity searching & confidence scoring
│   ├── tools/
│   │   ├── __init__.py
│   │   ├── classifier.py           # Intent/severity classification wrappers
│   │   ├── escalation.py           # Ticket escalation coordinator
│   │   ├── knowledge.py            # search_knowledge_base tool wrapper
│   │   ├── logger.py               # Observability dual-writer logging tool
│   │   └── tickets.py              # SQLite ticket lifecycle coordinator
│   └── __init__.py
├── tests/
│   ├── test_agent.py               # End-to-end workflow graph integration tests
│   └── test_tools.py               # Tool unit tests (SQLite, classifiers, fallbacks)
├── .env.example                    # Template environment variables file
├── CLAW.md                         # Detailed system technical specification
├── pyproject.toml                  # Project dependency management configuration
└── README.md                       # Setup and operational usage guide
```

---

## 2. Prerequisites & Environment Setup

- Python 3.11+
- [uv](https://github.com/astral-sh/uv) (Fast Python package installer and resolver)

### 2.1 Configuration
1. Copy the environment template:
   ```bash
   cp .env.example .env
   ```
2. Populate the required Gemini API Key inside `.env`:
   ```env
   GEMINI_API_KEY="your-google-gemini-api-key-here"
   SQLITE_DB_PATH="eko_support.db"
   CHROMADB_PERSIST_DIR="data/chroma_db"
   ```

### 2.2 Dependency Installation
Use `uv` to automatically synchronize and compile all project dependencies in a local virtual environment:
```bash
uv sync
```
This sets up a `.venv` directory containing:
- `langgraph` (StateGraph workflow orchestration)
- `fastapi` & `uvicorn` (Server gateway)
- `chromadb` (Vector document indexer)
- `sentence-transformers` (Local token embedding)
- `google-generativeai` (Gemini API client)
- `pytest` (Testing environment)

---

## 3. Operations & Ingestion Guide

### 3.1 Ingest Knowledge Documents (RAG)
Before running queries or launching the server, you must ingest the markdown SOP documents in `data/knowledge_base/` into ChromaDB:
```bash
PYTHONPATH=. .venv/bin/python src/rag/pipeline.py
```
This loads, splits, generates local vectors via `all-MiniLM-L6-v2`, and persists the indexing database under `data/chroma_db`.

### 3.2 Executing the Test Suites
Run the unit and integration tests to verify database, tool, and graph routing correctness:
```bash
PYTHONPATH=. .venv/bin/pytest
```

---

## 4. Starting the API Server

Launch the local FastAPI server using Uvicorn:
```bash
PYTHONPATH=. .venv/bin/uvicorn src.api.main:app --reload
```
Once started, the API documentation is interactive at:
- **Swagger Docs**: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- **Redoc**: [http://127.0.0.1:8000/redoc](http://127.0.0.1:8000/redoc)

---

## 5. API Testing Examples (Curl Queries)

### 5.1 Submit a Standard Inquiry (Direct Grounded Response)
```bash
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "My customer tried to make a UPI transaction but got a Technical Decline."}'
```

### 5.2 Submit a Complex Inquiry (Offline Ticket Created)
```bash
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What are the Cashout commission slab rates for Gold Tier merchants in Uttar Pradesh?"}'
```

### 5.3 Submit a Compliance/Fraud Issue (Immediate Escalation)
```bash
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "I want to file a regulatory fraud complaint against Eko to the RBI ombudsman"}'
```

### 5.4 Fetch Support Ticket Details
```bash
curl http://127.0.0.1:8000/ticket/EKO-2026-0001
```

### 5.5 Fetch Audit Handoff Logs
```bash
curl http://127.0.0.1:8000/logs/EKO-2026-0001
```

### 5.6 Systems Health Check
```bash
curl http://127.0.0.1:8000/health
```

---

## 6. Production Readiness & Verification

The project includes built-in service layers, rate-limiting, WAL database connection pooling, and automated test suites to ensure zero-downtime operations and SLA compliance.

