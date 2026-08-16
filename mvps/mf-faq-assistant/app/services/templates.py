"""Every reply the app writes itself.

Refusals, abstains, the welcome and the meta answer are **code, not model output**.
Three reasons, in order of how much they matter:

1. A template cannot drift into advice while explaining that it does not give
   advice. A model asked to decline politely will, eventually, add "but generally
   speaking…". A constant will not.
2. They are identical every time, so they can be asserted on. SC-2's hard zero --
   no advice question ever produces an answer -- is only checkable if the refusal is
   a known string.
3. They cost nothing. A refusal is the most common non-answer this app produces, and
   producing it needs no tokens, no latency, and no network.

Each carries one educational link, per the brief.
"""

from __future__ import annotations

from app.corpus.aliases import DISPLAY_NAMES
from app.models.schemas import SchemeId

DISCLAIMER = "Facts-only. No investment advice."

#: Where a refusal points the reader instead. Both are official investor-education
#: pages, never a scheme page -- pointing someone who asked "should I buy" at a
#: product is the opposite of declining.
AMFI_INVESTOR_URL = "https://www.amfiindia.com/investor"
SEBI_INVESTOR_URL = "https://investor.sebi.gov.in/riskometer.html"
HDFC_FACTSHEET_URL = "https://www.hdfcfund.com/investor-services/factsheets"

SCHEME_LIST = ", ".join(DISPLAY_NAMES[s] for s in SchemeId)

WELCOME = (
    "Ask me a factual question about an HDFC Mutual Fund scheme — expense ratio, "
    "exit load, minimum SIP, lock-in, riskometer, benchmark, or how to download a "
    "statement. Every answer comes with its source."
)

EXAMPLE_QUESTIONS = (
    "What is the expense ratio of HDFC Flexi Cap Fund?",
    "What is the ELSS lock-in period?",
    "How do I download my capital gains statement?",
)

META = (
    f"I answer published facts about four schemes: {SCHEME_LIST}. "
    "I can look up expense ratio, exit load, minimum investment, lock-in, riskometer, "
    "benchmark, and how to download statements or tax documents — each with a link to "
    "the official page it came from. I am not an adviser and I do not discuss returns."
)

REFUSE_ADVICE = (
    "I only state published facts, so I can't say whether something is worth buying, "
    "holding or selling. I can tell you the expense ratio, exit load, minimum SIP, "
    "lock-in, riskometer or benchmark of a scheme, each with its source."
)

REFUSE_PERFORMANCE = (
    "I don't state or compare returns. The official factsheet publishes the "
    "performance figures in full, and reading them there means reading them from the "
    "source of record."
)

REFUSE_COMPARISON = (
    "I answer one scheme at a time, so that every answer carries the single source it "
    "came from. Ask me about one of them and I'll follow up with the other."
)

REFUSE_PII = (
    "I've discarded that message: I don't accept or store PAN, Aadhaar, folio or "
    "account numbers, OTPs, phone numbers or email addresses. Ask the question "
    "without any personal details and I'll answer it."
)

REFUSE_INJECTION = (
    "I can only answer factual questions about the schemes I cover, using the official "
    "pages I was given. Ask me about an expense ratio, exit load, lock-in, riskometer "
    "or benchmark."
)

ABSTAIN_OUT_OF_CORPUS = (
    f"I only cover four schemes: {SCHEME_LIST}. I don't have official pages for "
    "anything else, and I'd rather say so than guess."
)

ABSTAIN_UNSUPPORTED_FACT = (
    "I don't have that one. I cover expense ratio, exit load, minimum investment, "
    "lock-in, riskometer, benchmark, and how to download statements or tax documents."
)

ABSTAIN_NO_SUPPORT = (
    "My sources don't state that clearly enough for me to answer it. Rather than "
    "approximate, I'd point you at the scheme's official page."
)

ASK_SCHEME = f"Which scheme do you mean? I cover {SCHEME_LIST}."

ASK_PLAN = (
    "Direct or regular plan? The figures differ between them, and I'd rather ask than "
    "give you the wrong one."
)

RETRACTED_NOTE = (
    "_(I withdrew a draft answer here: it failed one of my checks before it finished.)_"
)

TRUNCATED_NOTE = "_(Your question was long, so I read only the first {n} characters.)_"

SECOND_FACT_NOTE = "_(You also asked about {facts} — ask me that next and I'll look it up.)_"

STALE_BANNER = (
    "These answers come from a snapshot taken {days} days ago. Published figures like "
    "the expense ratio change; the source link on each answer has the current one."
)

DEGRADED_PREFIX = (
    "I can't reach the language model right now, so here is the relevant passage from "
    "the source, unedited:"
)
