## Summary
- **Problem:** Describe the issue, bottleneck, or risk being addressed.
- **Solution:** Summarize the targeted engineering change.

## Changes Made
- Architecture / backend / retrieval / security changes
- Tests added or updated
- Documentation updated

## Verification Evidence
- [ ] `python -m pytest tests/ -v --cov=app`
- [ ] `python -m ruff check app tests main.py evaluation benchmarks --ignore E402,E501`
- [ ] `python -m black --check app tests main.py data evaluation benchmarks`
- [ ] `python -m bandit -r app -ll`
- [ ] `gitleaks detect --no-banner`
- [ ] Retrieval & safety evaluation re-run if RAG/agent behavior changed
- [ ] Docker build/runtime verified (or blocker explicitly noted)

## Security & Privacy Checklist
- [ ] No `.env`, API keys, tokens, credentials, or real patient records committed
- [ ] No unverified medical, compliance (FDA/HIPAA), or benchmark claims added
