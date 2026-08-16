"""Logging, with redaction that assumes the worst about what reaches a log record.

Two things must never appear in output: provider credentials, and anything a user
typed that looks like a personal identifier. The primary control for the second one
is the input guard, which drops a PII-bearing message before it travels anywhere.
This module is the depth behind it -- the case where a message reaches a log through
a path nobody planned, most often a traceback.

Redaction happens twice, at both ends of the pipeline. A ``Filter`` on the root
logger masks the message, its args, and the exception's own args, and applies to
every record including ones from libraries. A ``Formatter`` masks the *rendered*
output -- which is the only place a traceback's echoed source line can be caught,
because that text does not exist until formatting time.
"""

import logging
import re
import sys

#: Patterns that are redacted wherever they appear. Deliberately narrow: a pattern
#: that also matches "HDFC Top 100" or "1,00,000" would redact the corpus itself and
#: make the logs useless, which is how a redaction filter ends up switched off.
_REDACTIONS: tuple[tuple[re.Pattern[str], str], ...] = (
    # PAN: five letters, four digits, one letter.
    (re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b"), "[PAN]"),
    # Aadhaar: twelve digits in 4-4-4 grouping or unbroken, not preceded by a
    # currency marker (which would make it an amount, not an identifier).
    (re.compile(r"(?<![\w.%])(?<!₹)(?<!Rs)\b\d{4}\s?\d{4}\s?\d{4}\b(?![\w.%])"), "[AADHAAR]"),
    # Indian mobile numbers start 6-9 and run to ten digits.
    (re.compile(r"(?<![\d@.])\b[6-9]\d{9}\b(?![\d@.])"), "[PHONE]"),
    (re.compile(r"\b[\w.%+-]+@[\w.-]+\.[A-Za-z]{2,}\b"), "[EMAIL]"),
    # Folio / account numbers only count as such next to a word that says so --
    # otherwise every large figure in the corpus would be redacted.
    (
        re.compile(r"(?i)\b(folio|account|a/c|acct)\b[^\d\n]{0,12}\d[\d/-]{6,19}"),
        r"\1 [ACCOUNT]",
    ),
    # Provider keys. Prefix-anchored so ordinary hex in a hash is left alone.
    (re.compile(r"\b(sk|gsk|xai|pplx)-[A-Za-z0-9_\-]{12,}"), "[KEY]"),
    # Everything after an auth marker to end of line: "Authorization: Bearer <tok>"
    # has two words before the secret, so consuming one token leaves it exposed.
    (
        re.compile(r"(?i)\b(api[_-]?key|authorization|bearer|x-api-key)\b[^\n]*"),
        r"\1=[REDACTED]",
    ),
)


def redact(text: str) -> str:
    """Return `text` with credentials and personal identifiers masked."""
    for pattern, replacement in _REDACTIONS:
        text = pattern.sub(replacement, text)
    return text


class RedactingFormatter(logging.Formatter):
    """Redacts the *fully formatted* record, traceback included.

    :class:`RedactingFilter` cannot reach a traceback's rendered text: the exception
    is formatted later, by the formatter, and the rendering pulls in source lines
    from the files in the stack. Masking the exception's own args is not enough when
    the raising line itself contains the value. So redaction happens twice, at both
    ends of the pipeline, and this is the end that sees everything.
    """

    def format(self, record: logging.LogRecord) -> str:
        """Format the record, then mask anything sensitive in the result."""
        return redact(super().format(record))


class RedactingFilter(logging.Filter):
    """Masks secrets and identifiers in the message, its args, and any traceback.

    A ``Filter`` rather than a ``Formatter`` because formatters are per-handler and
    easy to bypass by adding a handler; a filter installed on the root logger sees
    every record that gets that far.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        """Rewrite the record in place, then let it through."""
        if isinstance(record.msg, str):
            record.msg = redact(record.msg)
        if record.args:
            if isinstance(record.args, dict):
                record.args = {k: _redact_value(v) for k, v in record.args.items()}
            else:
                record.args = tuple(_redact_value(a) for a in record.args)
        if record.exc_info and record.exc_info[1] is not None:
            exc = record.exc_info[1]
            exc.args = tuple(_redact_value(a) for a in exc.args)
        return True


def _redact_value(value: object) -> object:
    return redact(value) if isinstance(value, str) else value


_configured = False


def configure_logging(level: str = "INFO") -> None:
    """Install the redacting filter and a stream handler once per process."""
    global _configured
    if _configured:
        return
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(RedactingFormatter("%(asctime)s %(levelname)-7s %(name)s | %(message)s"))
    root = logging.getLogger()
    root.setLevel(level.upper())
    root.addHandler(handler)
    root.addFilter(RedactingFilter())
    handler.addFilter(RedactingFilter())
    _configured = True


def get_logger(name: str) -> logging.Logger:
    """Return a logger, configuring the root logger on first use."""
    from app.core.config import get_settings

    try:
        configure_logging(get_settings().log_level)
    except Exception:  # noqa: BLE001 -- logging must never be the thing that fails
        configure_logging()
    return logging.getLogger(name)
