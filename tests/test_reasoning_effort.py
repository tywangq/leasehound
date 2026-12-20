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
    assert seen["reasoning_effort"] == "none"
    assert seen["allowed_openai_params"] == ["reasoning_effort"]
    assert seen["temperature"] == 0


def test_existing_allowed_params_are_kept(monkeypatch):
    seen = _capture(monkeypatch)
    retrieval.completion(model="openai/gpt-6-luna", messages=[],
                         allowed_openai_params=["foo"], extra_body={"bar": 1})
    assert seen["allowed_openai_params"] == ["foo", "reasoning_effort"]
    assert seen["extra_body"] == {"bar": 1}


def test_non_reasoning_model_untouched(monkeypatch):
    seen = _capture(monkeypatch)
    retrieval.completion(model="ollama/llama3.1", messages=[])
    assert "reasoning_effort" not in seen and "allowed_openai_params" not in seen


def test_empty_setting_sends_nothing(monkeypatch):
    seen = _capture(monkeypatch)
    monkeypatch.setattr(retrieval, "REASONING_EFFORT", "")
    retrieval.completion(model="openai/gpt-6-luna", messages=[])
    assert "reasoning_effort" not in seen


def test_reasoning_on_drops_temperature(monkeypatch):
    seen = _capture(monkeypatch)
    monkeypatch.setattr(retrieval, "REASONING_EFFORT", "low")
    retrieval.completion(model="openai/gpt-6-luna", messages=[], temperature=0)
    assert seen["reasoning_effort"] == "low"
    assert "temperature" not in seen
