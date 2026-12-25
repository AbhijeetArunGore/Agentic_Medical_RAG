# Dependency Security Advisory Analysis (`pip-audit`)

**Source run:** GitHub Actions `security.yml` run `51832797547` on commit `a5512e3f6eea629dccae7843305295b2361b995f`  
**Audit date:** 2026-12-26  
**Finding count:** **14 advisory entries** (8 unique CVE/PYSEC identifiers) across **3 packages** (`chromadb`, `pillow`, `orjson`).  
**Upstream patch status:** Verified against PyPI on 2026-12-26 via `python -m pip index versions`. **No patched upstream releases exist yet** for any of the 3 packages (`chromadb 1.5.9`, `pillow 13.0.0`, and `orjson 3.13.0` are the latest versions on PyPI).

> Note: `pip-audit` reports several identifiers twice when both OSV/PyPI and GHSA/NVD feeds publish entries for the same package version. Every single reported entry is listed individually below—none are suppressed or ignored.

## Dependency Tree (Direct vs Transitive)

Verified locally via `python -m pip show`:

| Package | CI Version | Local Version | Latest PyPI | Relationship | Required By (Observed) |
|---|---|---|---|---|---|
| `chromadb` | `1.5.9` | `1.5.9` | `1.5.9` | **Direct** (`requirements.txt`: `chromadb>=0.5.0`) | `app/rag/vector_store.py` |
| `pillow` | `13.0.0` | `12.1.1` | `13.0.0` | **Transitive** | `streamlit`, `pytesseract`, `matplotlib`, `reportlab` (and PDF OCR fallback in `app/rag/ingestion.py`) |
| `orjson` | `3.13.0` | `3.11.7` | `3.13.0` | **Transitive** | `chromadb`, `langgraph-sdk`, `langsmith` |

Application code search across `app/**/*.py` confirmed **zero direct references** to `orjson`, `PIL.ImageMath`, `trust_remote_code`, `chromadb.HttpClient`, or `SimpleRBACAuthorizationProvider`.

---

## Individual Disposition of All 14 Advisory Entries

| # | Package & CI Ver. | Advisory ID | Feed Entry | Vulnerability Summary | Reachable in Current App Config? | Fix Available? | Disposition & Mitigation |
|---:|---|---|---|---|---|---|---|
| 1 | `chromadb 1.5.9` | `PYSEC-2026-311` | Entry 1 of 2 | Pre-auth RCE via `trust_remote_code=true` on HTTP `/api/v2/tenants/{tenant}/databases/{db}/collections` | **No** — app uses embedded `chromadb.PersistentClient(path=...)` only; ChromaDB HTTP server is not started or exposed. | No | **MITIGATED BY ARCHITECTURE / MONITOR.** Never deploy ChromaDB HTTP server v1.x without firewall/patch. |
| 2 | `chromadb 1.5.9` | `PYSEC-2026-311` | Entry 2 of 2 | Duplicate feed entry for `PYSEC-2026-311` (same HTTP `trust_remote_code` RCE). | **No** — same as #1. | No | **MITIGATED BY ARCHITECTURE / MONITOR.** |
| 3 | `chromadb 1.5.9` | `PYSEC-2026-3814` | Entry 1 of 1 | Authenticated RCE via `trust_remote_code=true` on `UPDATE_COLLECTION` HTTP endpoint. | **No** — HTTP server not run; `trust_remote_code` never enabled in app code. | No | **MITIGATED BY ARCHITECTURE / MONITOR.** |
| 4 | `chromadb 1.5.9` | `PYSEC-2026-3815` | Entry 1 of 1 | `SimpleRBACAuthorizationProvider` cross-tenant bypass (fails to verify tenant/db/collection scope). | **No** — `SimpleRBACAuthorizationProvider` not used; tenant scoping is enforced in FastAPI (`app/utils/auth.py` + `where={"tenant_id": ...}`). | No | **MITIGATED BY ARCHITECTURE / MONITOR.** Do not rely on ChromaDB RBAC for multi-tenancy. |
| 5 | `chromadb 1.5.9` | `PYSEC-2026-3813` | Entry 1 of 1 | Missing tenant authorization validation on ChromaDB HTTP API (`/api/v2/`). | **No** — HTTP API not exposed; single embedded local SQLite/HNSW store behind FastAPI auth. | No | **MITIGATED BY ARCHITECTURE / MONITOR.** |
| 6 | `pillow 13.0.0` | `CVE-2026-137940` | Entry 1 of 1 | `ImageMath` integer divide/modulo overflow (`INT32_MIN / -1` or `% -1`) causes SIGFPE crash on crafted mode-`I` TIFF. | **No** — app never calls `PIL.ImageMath`. **Hardened anyway** in `app/rag/ingestion.py`: OCR now rejects images > 25 MP and skips modes `I`, `I;16*`, `F`, normalizing remaining modes to `RGB`/`L`. | No | **CODE-HARDENED & MONITOR.** Upgrade Pillow immediately when `>13.0.0` ships. |
| 7 | `orjson 3.13.0` | `PYSEC-2026-4404` | Entry 1 of 2 | Heap buffer overflow in `orjson.dumps()` compact serializer for lists/tuples mixing strings and numbers. | **Low / Indirect** — `app/` uses stdlib `json`, not `orjson.dumps()` directly; transitive callers (`chromadb`, `langsmith`, `langgraph-sdk`) remain present in the environment. | No | **ACCEPTED TEMPORARY RISK / MONITOR.** Bound request payload sizes (`MAX_REQUEST_BODY_BYTES=2 MB`) and run containers non-root. |
| 8 | `orjson 3.13.0` | `PYSEC-2026-4404` | Entry 2 of 2 | Duplicate feed entry (detailed description) for `PYSEC-2026-4404`. | **Low / Indirect** — same as #7. | No | **ACCEPTED TEMPORARY RISK / MONITOR.** |
| 9 | `orjson 3.13.0` | `PYSEC-2026-4405` | Entry 1 of 2 | Dangling pointer read when `orjson.loads()` receives an already-released C-contiguous `memoryview`. | **No** — app never passes `memoryview` objects to `orjson.loads()`. | No | **MONITOR.** Upgrade when patched release ships. |
| 10 | `orjson 3.13.0` | `PYSEC-2026-4405` | Entry 2 of 2 | Duplicate feed entry (detailed description) for `PYSEC-2026-4405`. | **No** — same as #9. | No | **MONITOR.** |
| 11 | `orjson 3.13.0` | `PYSEC-2026-4403` | Entry 1 of 2 | Non-cryptographic XXH3 64-bit hash key cache collision in `orjson.loads()` could remap JSON keys. | **Low / Indirect** — FastAPI auth/RBAC headers (`X-API-Key` / `Authorization: Bearer`) and HMAC/secret comparisons do **not** parse signed JWTs via `orjson`. Still, transitive libs import `orjson`. | No | **MONITOR.** Never use `orjson.loads()` to verify signed security tokens. |
| 12 | `orjson 3.13.0` | `PYSEC-2026-4403` | Entry 2 of 2 | Duplicate feed entry (detailed description) for `PYSEC-2026-4403`. | **Low / Indirect** — same as #11. | No | **MONITOR.** |
| 13 | `orjson 3.13.0` | `PYSEC-2026-4406` | Entry 1 of 2 | Heap buffer overflow (`]` write past buffer) in `orjson.dumps()` compact serializer for deeply nested arrays. | **Low / Indirect** — `app/` uses stdlib `json`, bounded API payload sizes (`2 MB`), and shallow typed Pydantic response schemas. | No | **MONITOR.** Upgrade when patched release ships. |
| 14 | `orjson 3.13.0` | `PYSEC-2026-4406` | Entry 2 of 2 | Duplicate feed entry (detailed description) for `PYSEC-2026-4406`. | **Low / Indirect** — same as #13. | No | **MONITOR.** |

---

## Ongoing Monitoring & Upgrade Triggers

1. **Automated CI re-scanning:** `.github/workflows/security.yml` runs `pip-audit` on every push and PR to `main` and `feature/production-hardening` (no findings suppressed).
2. **Immediate upgrade triggers:**
   - Upgrade `chromadb` once a release patching `PYSEC-2026-311`, `PYSEC-2026-3813`, `PYSEC-2026-3814`, and `PYSEC-2026-3815` is published on PyPI. **Mandatory before ever running ChromaDB in client/server mode.**
   - Upgrade `pillow` once a release patching `CVE-2026-137940` (`> 13.0.0`) is published.
   - Upgrade `orjson` once a release patching `PYSEC-2026-4403..4406` (`> 3.13.0`) is published.
3. **Defense-in-depth controls active today:**
   - Embedded-only ChromaDB (`PersistentClient`), never HTTP server.
   - Application-level credential-derived RBAC (`API_KEY_SCOPES`) with tenant metadata filtering.
   - OCR pixel cap (`25,000,000` pixels), mode rejection (`I`, `I;16*`, `F`), and safe `RGB`/`L` conversion in `app/rag/ingestion.py`.
   - `MAX_REQUEST_BODY_BYTES=2 MB`, `MAX_UPLOAD_SIZE_MB=10 MB`, strict Pydantic schemas, and non-root Docker execution.
   - Stdlib `json` used across `app/` rather than direct `orjson` calls.

## Limitation

Because upstream patches are not yet released on PyPI, these 14 advisories remain **open in `pip-audit`** and are **not** marked resolved. Architecture-level non-reachability reduces immediate exploitability but does not replace upgrading to patched upstream versions once available.
