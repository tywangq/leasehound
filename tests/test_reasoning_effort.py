"""The completion wrapper adds reasoning_effort for GPT-5/6 models and leaves others alone."""
from leasehound import retrieval


def _capture(monkeypatch):
    seen = {}

    def fake(*args, **kwargs):
        seen.update(kwargs)
        return "ok"

    monkeypatch.setattr(retrieval, "_litellm_completion", fake)
    return seen


def test_gpt6_gets_reasoning_effort_none(monkeypatch):
    seen = _capture(monkeypatch)
    retrieval.completion(model="openai/gpt-6-luna", messages=[], temperature=0)
    assert seen["extra_body"] == {"reasoning_effort": "none"}
    assert seen["temperature"] == 0


def test_existing_extra_body_is_kept(monkeypatch):
    seen = _capture(monkeypatch)
    retrieval.completion(model="openai/gpt-6-luna", messages=[], extra_body={"foo": 1})
    assert seen["extra_body"] == {"foo": 1, "reasoning_effort": "none"}


def test_non_reasoning_model_untouched(monkeypatch):
    seen = _capture(monkeypatch)
    retrieval.completion(model="ollama/llama3.1", messages=[])
    assert "extra_body" not in seen


def test_empty_setting_sends_nothing(monkeypatch):
    seen = _capture(monkeypatch)
    monkeypatch.setattr(retrieval, "REASONING_EFFORT", "")
    retrieval.completion(model="openai/gpt-6-luna", messages=[])
    assert "extra_body" not in seen


def test_reasoning_on_drops_temperature(monkeypatch):
    seen = _capture(monkeypatch)
    monkeypatch.setattr(retrieval, "REASONING_EFFORT", "low")
    retrieval.completion(model="openai/gpt-6-luna", messages=[], temperature=0)
    assert seen["extra_body"] == {"reasoning_effort": "low"}
    assert "temperature" not in seen
