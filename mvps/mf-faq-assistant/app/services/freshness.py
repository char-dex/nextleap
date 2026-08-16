"""How old the corpus is, and what to say about it.

Every answer carries the snapshot date, because a fact with a date and a link is
checkable and a fact without one asks to be trusted. This is also the honest answer
to "is this number current?": it is current as of a stated date, and the link is
right there.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from app.models.schemas import Manifest


@dataclass(slots=True)
class Freshness:
    """The snapshot's age and whether it warrants a warning."""

    built_at: date
    days_old: int
    is_stale: bool

    @property
    def line(self) -> str:
        """The line appended to every answer."""
        return f"Last updated from sources: {self.built_at.isoformat()}"


def assess(manifest: Manifest, stale_after_days: int, today: date | None = None) -> Freshness:
    """Measure the snapshot's age.

    A `built_at` in the future -- clock skew, or a machine in another timezone --
    clamps to zero rather than producing a negative age and a nonsensical banner.
    """
    now = today or date.today()
    days = max((now - manifest.built_at).days, 0)
    return Freshness(built_at=manifest.built_at, days_old=days, is_stale=days > stale_after_days)
