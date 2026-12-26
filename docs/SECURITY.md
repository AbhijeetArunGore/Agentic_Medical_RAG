# Security, Privacy, and Safety Architecture

> **Clinical Disclaimer:** Agentic Medical RAG is an educational and engineering research prototype. It is **not** a clinically validated medical device and is **not** HIPAA-certified or FDA/CE-cleared. Only synthetic data is stored in this repository.

---

## Implemented Controls

| Control Area | Implementation | Verification |
|---|---|---|
| **Optional API Key Auth & Rotation** | `API_KEY` + `API_KEYS` (comma-separated Pydantic `SecretStr` values) for zero-downtime key rotation, checked against every active key via `hmac.compare_digest`. Disabled when unset for local dev. | `test_optional_api_key_authentication`, `test_api_key_rotation_accepts_primary_and_secondary` |
| **Security Headers** | `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: strict-origin-when-cross-origin`, `Cache-Control: no-store`, `Permissions-Policy`. | `test_security_headers_and_request_id` |
| **CORS Hardening** | Defaults to `http://localhost:8501,http://127.0.0.1:8501`. Automatically disables `allow_credentials` if wildcard `*` is explicitly configured. | `app/api/routes.py` |
| **Request Size & Input Validation** | `MAX_REQUEST_BODY_BYTES` middleware returns HTTP `413`; Pydantic validates `patient_id` (`^[A-Za-z0-9_\-\.]+$`, max 64), `query` length (3–2000), `patient_history` max 20,000 chars. | `test_oversized_payload_rejected_413`, `test_invalid_patient_id_rejected` |
| **Rate Limiting** | Thread-safe per-client sliding-window limiter (`RATE_LIMIT_PER_MINUTE`), returns `429` with `Retry-After`. Set to `0` by default in local dev; `120` in `docker-compose.yml`. | `test_rate_limiter_enforces_429` |
| **Error Sanitization** | HTTP `500` and `503` responses return generic messages referencing `X-Request-ID`; raw exception text and stack traces are logged server-side only. | `test_sanitized_errors_when_dependencies_fail` |
| **Path Traversal Protection** | `DocumentIngestor._validate_path_safety` rejects null bytes, sensitive config files (`.env*`, `id_rsa`, `id_ed25519`), and paths outside `allowed_base_dirs`. | `test_path_traversal_blocks_existing_outside_file_and_env` |
| **Prompt Injection Defense** | `SkepticAgent` strips zero-width characters and scans queries + retrieved documents for instruction-override phrases, DAN jailbreaks, and delimiter spoofing (`<system>`, `[INST]`, `<<SYS>>`). `MedicalGenerator.format_prompt()` wraps retrieved text inside `<retrieved_evidence untrusted="true">`. | `test_prompt_injection_variants_and_zero_width_evasion`, `test_generator_prompt_delimiters_and_chunk_ref_provenance` |
| **Clinical Contraindication Gates** | `SkepticAgent` checks ACEi/ARB class (including `ramipril`, `valsartan`, `telmisartan`, etc.) in renal artery stenosis, numeric `eGFR < 30` or `creatinine >= 2.0` for metformin, and `creatinine >= 1.3` / AKI for NSAIDs. | `test_numeric_contraindications_and_expanded_arb_detection` |
| **Dependency Advisory Triage** | All 14 `pip-audit` advisories (8 unique IDs across `chromadb 1.5.9`, `pillow 13.0.0`, `orjson 3.13.0`) individually analyzed with zero patched upstream PyPI releases as of 2026-12-26. OCR path hardened against mode-`I`/`F` images and >25 MP decompression bombs. | [docs/SECURITY_ADVISORIES.md](SECURITY_ADVISORIES.md), `tests/unit/test_ollama_and_ocr.py` |
| **Secret Scanning** | Gitleaks scans Git history with **0 leaks found**. CI workflow adds `gitleaks/gitleaks-action@v2` and `pip-audit`. | Verified locally & in GitHub Actions `security.yml` |
| **Container Hardening** | Multi-stage CPU-only `/opt/venv` Dockerfile (`3.35 GB`, avoided 3+ GB CUDA wheels) running as non-root `appuser` (UID `10001`, `/usr/sbin/nologin`); `docker-compose.yml` adds `no-new-privileges:true`, `cap_drop: [ALL]`, resource limits (`2g`), named `hf_model_cache` volume, and localhost port binding (`127.0.0.1`). | Image build **PASS** in CI `docker-build` **and** local Docker Compose runtime **PASS** (`docker inspect` confirmed `CapDrop=[ALL]`, `no-new-privileges:true`, `uid=10001`, `api` `585 MiB / 2 GiB`) |
| **Privacy-Safe Logging & Telemetry** | Retriever logs SHA-256 query prefix + length (not raw query text); Historian logs query length; Prometheus `/metrics` labels only low-cardinality operational keys (zero patient IDs, queries, or secrets). | `test_metrics_endpoint_is_privacy_safe`, `test_retriever_logs_do_not_expose_raw_query` |
| **SAST & Secret Scanning** | `bandit -r app -ll` exits `0` (**0 Medium, 0 High** after defaulting `API_HOST=127.0.0.1`); `gitleaks detect` reports **0 leaks**. | Verified locally |

---

## Known Security Limitations

1. **Open upstream dependency advisories (14 entries / 8 unique IDs):** No patched releases exist yet on PyPI for `chromadb 1.5.9`, `pillow 13.0.0`, or `orjson 3.13.0`. Embedded-only ChromaDB and OCR hardening reduce direct exploitability; see [docs/SECURITY_ADVISORIES.md](SECURITY_ADVISORIES.md) for the full disposition table.
2. **Regex-based prompt injection detection** can be bypassed by sophisticated paraphrasing or non-English payloads; it is a defense-in-depth layer, not a guarantee.
3. **In-memory rate limiting** resets on restart and is per-process; production multi-replica deployments should enforce limits at an API gateway or Redis-backed limiter.
4. **Scoped API Keys (`API_KEY_SCOPES`) vs Full IdP:** `API_KEY_SCOPES` provides credential-derived RBAC (`admin`/`user`/`reader`) and tenant ownership checks without relying on client-supplied headers, while legacy `API_KEY`/`API_KEYS` remains shared-secret auth for single-user dev. Production deployments should adopt OAuth2/OIDC + external secrets manager.
5. **No streaming body-size enforcement** for chunked `Transfer-Encoding` requests lacking `Content-Length` (enforce at reverse proxy).
6. **Binary PDF OCR** runs synchronously via `pytesseract` when installed; malformed/oversized/mode-`I`/`F` images are guarded in `app/rag/ingestion.py`.
