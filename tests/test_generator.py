"""Unit tests for MedicalGenerator and prompt formatting."""

from app.rag.generator import MedicalGenerator


def test_generator_prompt_formatting():
    """Test format_prompt produces structured string containing patient ID and documents."""
    generator = MedicalGenerator()
    patient_id = "PAT-999"
    trends = ["Creatinine: 1.5 mg/dL", "HbA1c: 8.0%"]
    documents = ["Guideline A: Use SGLT2 inhibitors", "Guideline B: Monitor kidney function"]

    prompt = generator.format_prompt(patient_id, trends, documents)

    assert patient_id in prompt
    assert "Creatinine: 1.5 mg/dL" in prompt
    assert "Guideline A" in prompt


def test_generator_briefing_synthesis():
    """Test briefing generation output."""
    generator = MedicalGenerator()
    briefing = generator.generate_briefing(
        patient_id="PAT-999",
        trends=["Rising Creatinine"],
        documents=["Guideline for Kidney Care"],
    )

    assert isinstance(briefing, str)
    assert len(briefing) > 0
    assert "PAT-999" in briefing



def test_generator_uses_ollama_provider(monkeypatch):
    """Live-provider mode calls Ollama and returns its message content."""
    import httpx
    from app.rag.generator import settings

    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {"message": {"content": "Evidence-grounded summary."}}

    calls = {}

    def fake_post(url, json, timeout):
        calls.update({"url": url, "payload": json, "timeout": timeout})
        return FakeResponse()

    monkeypatch.setattr(settings, "MOCK_LLM", False)
    monkeypatch.setattr(settings, "LLM_PROVIDER", "ollama")
    monkeypatch.setattr(settings, "OLLAMA_BASE_URL", "http://ollama:11434")
    monkeypatch.setattr(settings, "OLLAMA_MODEL", "qwen2.5:3b-instruct")
    monkeypatch.setattr(settings, "OLLAMA_TIMEOUT_SECONDS", 45)
    monkeypatch.setattr(httpx, "post", fake_post)

    result = MedicalGenerator().generate_briefing(
        patient_id="SYNTHETIC-1",
        trends=["Synthetic trend"],
        documents=["Synthetic guideline evidence."],
    )

    assert result == "Evidence-grounded summary."
    assert calls["url"] == "http://ollama:11434/api/chat"
    assert calls["payload"]["model"] == "qwen2.5:3b-instruct"
    assert calls["payload"]["stream"] is False
    assert calls["timeout"] == 45


def test_generator_does_not_fall_back_when_ollama_is_unavailable(monkeypatch):
    """Provider failure must surface rather than silently return mock output."""
    import httpx
    import pytest
    from app.rag.generator import settings

    monkeypatch.setattr(settings, "MOCK_LLM", False)
    monkeypatch.setattr(settings, "LLM_PROVIDER", "ollama")

    def failing_post(*args, **kwargs):
        raise httpx.ConnectError("Ollama unavailable")

    monkeypatch.setattr(httpx, "post", failing_post)

    with pytest.raises(httpx.ConnectError):
        MedicalGenerator().generate_briefing(
            patient_id="SYNTHETIC-2",
            trends=[],
            documents=["Synthetic guideline evidence."],
        )
