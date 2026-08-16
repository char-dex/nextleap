"""Application exception types.

Deliberately few. Most failure modes in this app are *outcomes* -- a refusal, an
abstain, a degraded answer -- rather than exceptions, because the pipeline is
supposed to always produce a reply. Exceptions are for the cases where continuing
would mean answering without the grounds to.
"""


class MFFaqError(Exception):
    """Base class, so a caller can catch everything this app raises."""


class ConfigError(MFFaqError):
    """A setting is missing or inconsistent with another setting."""


class CorpusError(MFFaqError):
    """The corpus snapshot is missing, unreadable, or internally inconsistent.

    Raised at startup, never mid-question: an app whose corpus is broken should say
    so on a setup screen rather than abstain on every question and look merely
    unhelpful.
    """


class ModelUnavailableError(MFFaqError):
    """The configured provider or local model could not be used.

    Caught by the pipeline and turned into the degraded outcome, which still shows
    the retrieved passage and its citation.
    """


class PreflightError(MFFaqError):
    """A credential check failed before any user question was accepted."""


class GuardTripped(MFFaqError):
    """A validator rejected content.

    Carries the guard's id so the pipeline can choose the right outcome: an advice
    lexicon hit becomes a refusal, an ungrounded number becomes an abstain.
    """

    def __init__(self, guard_id: str, detail: str = "") -> None:
        """Record which guard rejected the content, and why."""
        super().__init__(f"{guard_id}: {detail}" if detail else guard_id)
        self.guard_id = guard_id
        self.detail = detail
