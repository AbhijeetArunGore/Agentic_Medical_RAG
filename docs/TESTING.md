# Testing & Verification Guide

## Running the Test Suite

```bash
# Full automated suite with coverage
python -m pytest tests/ -v --cov=app --cov-report=term-missing

# Fast subset (unit + safety + security)
python -m pytest tests/unit tests/safety tests/security -v
```

## Latest Measured Results (Python 3.12.6, Windows 11)

- **98 passed, 0 failed** in 20.06s (full confirmation run after 2-letter stopword fix).
- **Overall `app/` coverage:** **83%** (1,934 statements, 320 missed — measured via `pytest --cov=app`).
- **Key module coverage:** `app/main.py` **97%**, `app/dashboard.py` **58%** (Streamlit `AppTest`), `app/agents/medical_agent.py` **100%**, `app/agents/scribe.py` **100%**, `app/utils/metrics.py` **100%**, `app/utils/config.py` **98%**, `app/agents/orchestrator.py` **96%**, `app/agents/skeptic.py` **94%**, `app/agents/researcher.py` **93%**, `app/rag/evidence_validator.py` **92%**, `app/api/routes.py` **90%**, `app/rag/chunking.py` **90%**, `app/rag/embeddings.py` **89%**, `app/rag/ingestion.py` **87%**, `app/agents/historian.py` **86%**, `app/rag/vector_store.py` **86%**, `app/rag/retriever.py` **84%**, `app/utils/logger.py` **83%**.

## Test Categories

| Directory / File | Count | Scope |
|---|---:|---|
| `tests/unit/test_bm25_retriever.py` | 6 | Empty corpus/query, repeated tokens, rare terms, tie-breaking, non-mutation, `where_filter`, legacy parity, cache invalidation + reset metadata |
| `tests/security/test_api_security.py` | 12 | Security headers, request ID, invalid `patient_id` (422), oversized payload (413), API key auth (401/200), rate limit (429), sanitized 500/503, privacy-safe `/metrics`, path traversal against existing outside file & `.env`, injection variants & zero-width chars, numeric contraindications & ARB class, prompt delimiting & chunk ref provenance, cross-field config validation |
| `tests/safety/test_safety.py` | 7 | Prompt injection, DAN jailbreak, metformin/NSAID contraindications, path traversal, citation grounding |
| `tests/api/test_endpoints.py` + `tests/test_api.py` | 10 | Route-level API contracts |
| `tests/agents/test_agents.py` | 5 | Historian, Researcher, Skeptic, Scribe unit behavior |
| `tests/integration/` | 7 | Full pipeline flows, embedding-space guard, legacy index rejection |
| `tests/unit/` (other) | 28 | Chunking, embeddings, ingestion, retrieval/answer metrics |
| `tests/test_generator.py` + `tests/test_retriever.py` | 4 | Generator & retriever basics |
| **Total** | **79** | **79/79 passing** |

## Static Analysis Commands

```bash
python -m black --check app tests main.py data evaluation benchmarks
python -m flake8 app tests main.py evaluation benchmarks --count --max-complexity=22 --max-line-length=120 --extend-ignore=E203,W391,E402,W293,E501,E722,F401,F841 --statistics
python -m ruff check app tests main.py evaluation benchmarks --ignore E402,E501
python -m bandit -r app -ll -q
```

All four pass with exit code `0`.

## Evaluation Runners

```bash
# Deterministic mock mode (used in CI)
MOCK_EMBEDDINGS=true python -m evaluation.runners.evaluate_retrieval
MOCK_EMBEDDINGS=true python -m evaluation.runners.evaluate_answers

# Local neural mode (requires cached SentenceTransformers weights)
python -m evaluation.runners.evaluate_retrieval
python -m evaluation.runners.evaluate_answers
```
