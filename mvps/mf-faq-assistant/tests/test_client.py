"""Provider registry and the credential preflight (E-63, E-65)."""

import pytest

from app.agents import client as client_mod
from app.agents.client import build_options, preflight, structured_response_format
from app.core.config import get_settings
from app.core.exceptions import PreflightError
from app.models.schemas import Grounding


@pytest.fixture(autouse=True)
def _fresh_settings():
    get_settings.cache_clear()
    client_mod.get_chat_client.cache_clear()
    yield
    get_settings.cache_clear()
    client_mod.get_chat_client.cache_clear()


def test_every_provider_has_a_builder():
    from app.core.config import ModelProvider

    assert set(client_mod._CLIENT_BUILDERS) == set(ModelProvider.__args__)


def test_preflight_names_the_variable_to_set(monkeypatch):
    monkeypatch.setenv("MODEL_PROVIDER", "groq")
    # An empty environment variable rather than deleting it: a real .env file on the
    # developer's machine would otherwise supply the key back.
    monkeypatch.setenv("GROQ_API_KEY", "")
    with pytest.raises(PreflightError) as excinfo:
        preflight()
    message = str(excinfo.value)
    assert "GROQ_API_KEY" in message
    # A missing key is not fatal: retrieval still works and answers degrade to the
    # retrieved passage. The message says so rather than implying a dead app.
    assert "degrade" in message


def test_preflight_passes_when_the_key_is_present(monkeypatch):
    monkeypatch.setenv("MODEL_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    preflight()


def test_ollama_needs_a_host_not_a_key(monkeypatch):
    monkeypatch.setenv("MODEL_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_HOST", "http://localhost:11434")
    preflight()
    monkeypatch.setenv("OLLAMA_HOST", "   ")
    get_settings.cache_clear()  # settings are cached per process, by design
    with pytest.raises(PreflightError):
        preflight()


def test_options_carry_the_per_call_token_cap():
    options = build_options(max_tokens=96)
    assert options["max_tokens"] == 96


def test_structured_output_is_requested_in_the_providers_own_dialect(monkeypatch):
    monkeypatch.setenv("MODEL_PROVIDER", "groq")
    monkeypatch.setenv("STRUCTURED_OUTPUT_MODE", "json_object")
    assert structured_response_format(Grounding) is not None
    monkeypatch.setenv("STRUCTURED_OUTPUT_MODE", "prompt")
    get_settings.cache_clear()
    # `prompt` mode sends no response_format at all, for models that reject it.
    assert structured_response_format(Grounding) is None
