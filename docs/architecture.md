# Architecture Design Document (HLD & LLD)

## Executive Summary

**Agentic Medical RAG** is a research prototype for evidence-grounded clinical decision support (CDS). Given a clinician's question and a synthetic patient history, it runs a four-step LangGraph workflow:

1. **Historian** extracts lab trends and risk flags (e.g., creatinine, HbA1c, blood pressure, renal artery stenosis).
2. **Researcher** searches local clinical guidelines using hybrid retrieval (dense embeddings + Okapi BM25).
3. **Skeptic** checks for prompt injection, insufficient evidence, and known cardiorenal contraindications (ACEi/ARB in bilateral renal artery stenosis, metformin when eGFR < 30 or creatinine ≥ 2.0, NSAIDs during renal stress).
4. **Scribe** produces a citation-linked briefing or a structured safety halt / abstention advisory with a clinical disclaimer.

It is an educational engineering project — **not** a clinically validated or FDA/CE-cleared medical device.

---

## High-Level Design (HLD)

```mermaid
flowchart TD
    Client["Clinician / API Client / Streamlit UI"] -->|HTTP JSON + X-Request-ID| MW["FastAPI Security & Observability Middleware"]
    MW --> API["FastAPI Routes (app/api/routes.py)"]
    API -->|/health, /ready, /metrics| Probes["Probes & Prometheus Registry"]
    API -->|/documents/ingest| Ingest["DocumentIngestor + MedicalChunker"]
    Ingest --> Chroma[(ChromaDB Persistent HNSW)]
    API -->|/query| MedAgent["MedicalAgent (single-turn)"]
    API -->|/evaluate-patient| Graph["LangGraph Workflow (MemorySaver)"]

    subgraph MultiAgent ["Bounded 4-Node StateGraph"]
        H["1. Historian"] --> R["2. Researcher"]
        R --> S["3. Skeptic"]
        S -->|verified or halt/abstain| SC["4. Scribe"]
    end

    Graph --> MultiAgent
    MedAgent --> Ret["MedicalRetriever"]
    R --> Ret
    Ret --> Chroma
    Ret --> BM25["BM25SearchIndex (Inverted Posting Lists)"]
    R --> Gen["MedicalGenerator (Mock Deterministic / Optional OpenAI)"]
```

### Key Architectural Choices

- **Pattern:** Modular monolith (FastAPI + LangGraph + local ChromaDB). Microservices are intentionally avoided at this dataset scale to minimize network overhead and operational complexity.
- **Scalability:** Thread-safe lazy singletons (`_init_lock`), ChromaDB `RLock` around mutating calls, in-memory inverted-index BM25 with generation-based invalidation, optional sliding-window rate limiting.
- **Fault Tolerance:** Embedding-space mismatch guard (`IncompatibleEmbeddingSpaceError`), bounded cloud LLM retries with exponential backoff and jitter (skipping non-retryable 4xx errors), sanitized error responses, readiness probe separation (`/health` vs `/ready`).
- **Observability:** `contextvars`-based `X-Request-ID` propagation across text or JSON logs, `X-Response-Time-MS` response header, privacy-safe Prometheus `/metrics` (zero patient IDs, prompts, or secrets).

---

## Low-Level Design (LLD)

### Sequence Diagram (`POST /evaluate-patient`)

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant MW as Security/Metrics Middleware
    participant API as FastAPI Route
    participant H as HistorianAgent
    participant R as ResearcherAgent
    participant RET as MedicalRetriever
    participant S as SkepticAgent
    participant SC as ScribeAgent

    C->>MW: POST /evaluate-patient (JSON)
    MW->>MW: Size limit (413), optional API key (401), rate limit (429)
    MW->>API: Forward with X-Request-ID
    API->>H: Initial AgentState (thread_id=uuid4)
    H->>R: patient_history, clinical_trends, query
    R->>RET: retrieve_with_diagnostics(query, top_k=4)
    RET-->>R: RetrievalResult (chunks + diagnostics)
    R->>S: draft_briefing, retrieved_chunks (with chunk_id provenance)
    S->>S: Injection audit, sufficiency check, contraindication checks
    S->>SC: verified, abstained, contradictions, safety_flags
    SC-->>API: final_report, citations, validated_citations
    API-->>MW: EvaluationResponse
    MW-->>C: 200 OK + security headers + X-Request-ID + X-Response-Time-MS
```

### Storage & Persistence

- **Vector Store (`app/rag/vector_store.py`):** Persistent ChromaDB collection (`hnsw:space: cosine`) storing `embedding_model`, `embedding_mode`, and `embedding_dim` metadata. Operations that mutate contents increment a monotonic `generation` counter so `MedicalRetriever` rebuilds its BM25 index automatically.
- **State Checkpointing (`app/agents/orchestrator.py`):** Currently uses LangGraph `MemorySaver` with unique per-request `thread_id` UUIDs (isolates patient runs within a process; not durable across restarts).

### Known Architectural Limitations

1. `MemorySaver` and `_SlidingWindowRateLimiter` are process-local (not shared across multiple replicas).
2. The default knowledge base holds 6 synthetic cardiorenal guidelines; evaluation metrics reflect that small synthetic corpus.
3. No asynchronous task queue or PostgreSQL persistence layer is implemented yet.
