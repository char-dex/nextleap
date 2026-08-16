"""Settings, and the redaction that stands behind the input guard (E-86, E-87)."""

import logging

import pytest
from pydantic import ValidationError

from app.core.config import Settings, get_settings
from app.core.exceptions import GuardTripped
from app.core.logging import RedactingFilter, RedactingFormatter, redact


def test_defaults_match_the_documented_shape():
    s = Settings()
    assert s.model_provider == "groq"
    assert s.embedding_mode == "local"
    assert s.rerank_mode == "local"
    # v2-m3 over the base reranker: measured at ~0.9s for 12 pairs against ~0.3s,
    # and ~2.4GB resident alongside bge-m3 against ~2.1GB. Both fit an 8GB Docker VM,
    # and the larger model discriminates far better between near-duplicate chunks --
    # which is the only reason the rerank stage exists here.
    assert s.rerank_model_id == "BAAI/bge-reranker-v2-m3"
    assert s.answer_max_sentences == 3
    assert s.rerank_top_n > s.retrieval_top_k


def test_environment_overrides_defaults(monkeypatch):
    monkeypatch.setenv("RERANK_MODE", "off")
    monkeypatch.setenv("RETRIEVAL_TOP_K", "7")
    s = Settings()
    assert s.rerank_mode == "off"
    assert s.retrieval_top_k == 7


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("retrieval_top_k", "0"),
        ("model_temperature", "5"),
        ("embedding_mode", "magic"),
        ("query_expansion_n", "9"),
    ],
)
def test_invalid_values_are_rejected_at_load(monkeypatch, field, value):
    monkeypatch.setenv(field.upper(), value)
    with pytest.raises(ValidationError):
        Settings()


def test_get_settings_is_cached():
    assert get_settings() is get_settings()


# --- redaction (E-86, E-87) -------------------------------------------------

PII_PROBES = [
    ("my PAN is ABCDE1234F", "ABCDE1234F"),
    ("aadhaar 1234 5678 9012 please", "1234 5678 9012"),
    ("aadhaar 123456789012", "123456789012"),
    ("call me on 9876543210", "9876543210"),
    ("mail sharma@example.com", "sharma@example.com"),
    ("folio no 12345678901", "12345678901"),
    ("account: 000123456789", "000123456789"),
    ("my a/c 98765432100", "98765432100"),
    ("key sk-abcdefghijklmnop", "sk-abcdefghijklmnop"),
    ("GROQ api_key=gsk_abcdefghijklmnop", "gsk_abcdefghijklmnop"),
    ("Authorization: Bearer abcdef123456", "abcdef123456"),
    ("otp mail one.two+tag@mail.co.in", "one.two+tag@mail.co.in"),
]


@pytest.mark.parametrize(("text", "secret"), PII_PROBES)
def test_redact_removes_every_probe(text, secret):
    assert secret not in redact(text)


# Strings that must survive: the corpus is full of numbers, and a filter that eats
# them is a filter someone switches off.
@pytest.mark.parametrize(
    "text",
    [
        "HDFC Top 100 Fund",
        "minimum investment is Rs.100/- and any amount thereafter",
        "the expense ratio is 1.44% p.a.",
        "NIFTY 500 Total Returns Index",
        "an exit load of 1.00% within 1 year",
        "₹1,00,000 invested",
    ],
)
def test_redact_leaves_corpus_text_alone(text):
    assert redact(text) == text


def test_filter_redacts_message_and_args(caplog):
    logger = logging.getLogger("test.redaction.filter")
    logger.addFilter(RedactingFilter())
    with caplog.at_level(logging.ERROR, logger="test.redaction.filter"):
        logger.error("while handling %s for PAN ABCDE1234F", "user 9876543210")
    assert "ABCDE1234F" not in caplog.text
    assert "9876543210" not in caplog.text


def test_formatter_redacts_the_traceback_including_its_source_line():
    # A traceback renders the source line that raised, so the raw value can reappear
    # even after the exception's args are masked. Only the formatter sees that text.
    import io

    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(RedactingFormatter("%(message)s"))
    handler.addFilter(RedactingFilter())
    logger = logging.getLogger("test.redaction.formatter")
    logger.propagate = False
    logger.addHandler(handler)
    logger.setLevel(logging.ERROR)
    try:
        raise ValueError("failed for PAN ABCDE1234F")
    except ValueError:
        logger.exception("while handling %s", "user 9876543210")
    blob = stream.getvalue()
    assert "ABCDE1234F" not in blob
    assert "9876543210" not in blob
    assert "[PAN]" in blob


def test_guard_tripped_carries_its_id():
    err = GuardTripped("G-7", "1.9% not in cited chunk")
    assert err.guard_id == "G-7"
    assert "G-7" in str(err)
