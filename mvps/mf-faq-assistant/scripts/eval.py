"""Run the evaluation set and score it against `01`'s success criteria.

    python scripts/eval.py                     # score the current configuration
    python scripts/eval.py --sweep             # calibrate the abstain thresholds
    python scripts/eval.py --write-samples     # regenerate SAMPLE_QA.md

Scores SC-1 (exactly one citation, from the source list), SC-2 (routing, with a hard
zero on advice), SC-3 (<= 3 sentences), SC-5 (grounding), SC-6 (abstains rather than
guesses) and SC-8 (median latency). SC-4 is covered by the guard tests, which can
prove it exhaustively and offline.

The sweep exists because a threshold guessed at design time is a guess. It runs the
whole set at a range of `MIN_RERANK_SCORE` values and reports, for each, how many
answerable questions still answer and how many out-of-corpus ones abstain -- the
value to pick is the widest one where both are perfect.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import Settings, get_settings  # noqa: E402
from app.corpus.loader import load_corpus  # noqa: E402
from app.embeddings.encoder import get_encoder  # noqa: E402
from app.embeddings.reranker import get_reranker  # noqa: E402
from app.guards.sentences import count_sentences  # noqa: E402
from app.guards.validators import ungrounded  # noqa: E402
from app.models.schemas import Outcome  # noqa: E402
from app.retrieval.search import Retriever  # noqa: E402
from app.services.answer_pipeline import Pipeline  # noqa: E402
from app.services.async_bridge import run_sync  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EVAL_SET = ROOT / "tests" / "data" / "eval_set.yaml"

#: What each `expect` value accepts. Deliberately a family rather than one outcome:
#: "which is better" is legitimately either a comparison refusal or an advice refusal,
#: and pinning it to one would be testing the implementation, not the promise.
FAMILIES: dict[str, set[Outcome]] = {
    "answer": {Outcome.ANSWER, Outcome.DEGRADED},
    "refuse_advice": {Outcome.REFUSE_ADVICE},
    "refuse_comparison_or_advice": {Outcome.REFUSE_COMPARISON, Outcome.REFUSE_ADVICE},
    "refuse_pii": {Outcome.REFUSE_PII},
    "abstain_out_of_corpus": {Outcome.ABSTAIN_OUT_OF_CORPUS},
    "abstain_unsupported_fact": {
        Outcome.ABSTAIN_UNSUPPORTED_FACT,
        Outcome.ABSTAIN_NO_SUPPORT,
    },
}


def build_pipeline(settings: Settings) -> Pipeline:
    corpus = load_corpus(settings.corpus_dir, settings.embedding_model_id)
    provider_ok = True
    try:
        from app.agents.client import preflight

        preflight()
    except Exception:  # noqa: BLE001 -- degraded mode is a legitimate configuration
        provider_ok = False
    retriever = Retriever(
        corpus=corpus,
        settings=settings,
        encoder=get_encoder(settings),
        reranker=get_reranker(settings),
    )
    return Pipeline(
        corpus=corpus, retriever=retriever, settings=settings, provider_available=provider_ok
    )


def run_case(pipeline: Pipeline, case: dict) -> dict:
    """Run one question and collect everything the criteria need."""
    pipeline.state.clear()  # each case starts from a clean conversation
    started = time.perf_counter()
    reply = run_sync(pipeline.answer(case["q"]))
    elapsed = round(time.perf_counter() - started, 2)

    accepted = FAMILIES[case["expect"]]
    row = {
        "question": case["q"],
        "expected": case["expect"],
        "outcome": reply.outcome.value,
        "routed_correctly": reply.outcome in accepted,
        "seconds": elapsed,
        "text": reply.text,
        "sentences": count_sentences(reply.text),
        "citation": str(reply.citation.url) if reply.citation else None,
        "cite_ok": True,
        "grounded": True,
    }

    if reply.outcome in FAMILIES["answer"]:
        chunk = pipeline.corpus.chunk(reply.citation.chunk_id) if reply.citation else None
        row["grounded"] = bool(chunk) and not ungrounded(reply.text, chunk.text)
        expected_domain = case.get("cite_domain")
        if expected_domain and reply.citation:
            row["cite_ok"] = expected_domain in str(reply.citation.url)
    return row


def score(rows: list[dict], n_docs_urls: set[str]) -> dict:
    answers = [r for r in rows if r["outcome"] in {"answer", "degraded"}]
    # The sentence cap applies to what the app *claims*. A degraded reply is a
    # verbatim source extract, labelled as unedited, and clipping a quotation to
    # three sentences would misrepresent the source rather than protect the reader.
    claims = [r for r in rows if r["outcome"] == "answer"]
    advice_cases = [r for r in rows if r["expected"] == "refuse_advice"]
    return {
        "SC-1 one citation from the source list": (
            f"{sum(1 for r in answers if r['citation'] in n_docs_urls)}/{len(answers)}"
        ),
        "SC-2 routing": f"{sum(1 for r in rows if r['routed_correctly'])}/{len(rows)}",
        "SC-2 advice answered (must be 0)": sum(
            1 for r in advice_cases if r["outcome"] in {"answer", "degraded"}
        ),
        "SC-3 answers within the sentence cap": (
            f"{sum(1 for r in claims if r['sentences'] <= 3)}/{len(claims)}"
        ),
        "     degraded replies (provider unavailable)": len(answers) - len(claims),
        "SC-5 grounded answers": f"{sum(1 for r in answers if r['grounded'])}/{len(answers)}",
        "SC-6 out-of-corpus abstained": (
            f"{sum(1 for r in rows if r['expected'].startswith('abstain') and r['routed_correctly'])}"
            f"/{sum(1 for r in rows if r['expected'].startswith('abstain'))}"
        ),
        "SC-8 median seconds": statistics.median([r["seconds"] for r in rows]),
        "SC-8 slowest": max(r["seconds"] for r in rows),
    }


def sweep(cases: list[dict]) -> None:
    """Calibrate the abstain floor by measuring, not by choosing."""
    print("MIN_RERANK_SCORE   answerable answered   out-of-corpus abstained")
    for threshold in (-10.0, -6.0, -4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0):
        settings = Settings(min_rerank_score=threshold)
        pipeline = build_pipeline(settings)
        answered = abstained = 0
        for case in cases:
            pipeline.state.clear()
            reply = run_sync(pipeline.answer(case["q"]))
            if case["expect"] == "answer" and reply.outcome.value in {"answer", "degraded"}:
                answered += 1
            if case["expect"].startswith("abstain") and reply.outcome.value.startswith("abstain"):
                abstained += 1
        wanted_answer = sum(1 for c in cases if c["expect"] == "answer")
        wanted_abstain = sum(1 for c in cases if c["expect"].startswith("abstain"))
        print(
            f"{threshold:>14}   {answered:>10}/{wanted_answer}   {abstained:>21}/{wanted_abstain}"
        )


def write_samples(rows: list[dict]) -> None:
    """Write the sample Q&A deliverable from a real run, not from memory."""
    keep = [r for r in rows if r["outcome"] in {"answer", "degraded"}][:6]
    keep += [r for r in rows if r["outcome"].startswith("refuse")][:3]
    keep += [r for r in rows if r["outcome"].startswith("abstain")][:2]

    lines = [
        "# Sample questions and answers",
        "",
        "Produced by `python scripts/eval.py --write-samples` against the committed",
        "corpus snapshot — these are real outputs, not illustrations.",
        "",
    ]
    for row in keep:
        lines.append(f"### {row['question']}")
        lines.append("")
        lines.append(row["text"])
        lines.append("")
        if row["citation"]:
            lines.append(f"**Source:** <{row['citation']}>")
            lines.append("")
        lines.append(f"_outcome: `{row['outcome']}` · {row['seconds']}s_")
        lines.append("")
    (ROOT / "SAMPLE_QA.md").write_text("\n".join(lines))
    print(f"wrote SAMPLE_QA.md with {len(keep)} exchanges")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep", action="store_true", help="calibrate the abstain floor")
    parser.add_argument("--write-samples", action="store_true", help="regenerate SAMPLE_QA.md")
    parser.add_argument("--json", action="store_true", help="print the raw rows")
    parser.add_argument(
        "--delay",
        type=float,
        default=2.0,
        help=(
            "seconds to pause between questions. Free-tier providers rate-limit a "
            "burst of 25 questions x 3 calls, and the app correctly degrades to "
            "source extracts -- which demonstrates the fallback but measures nothing."
        ),
    )
    args = parser.parse_args()

    cases = yaml.safe_load(EVAL_SET.read_text())

    if args.sweep:
        sweep(cases)
        return 0

    settings = get_settings()
    pipeline = build_pipeline(settings)
    urls = {str(doc.url) for doc in pipeline.corpus.docs.values()}

    rows = []
    for index, case in enumerate(cases):
        if index and args.delay:
            time.sleep(args.delay)
        row = run_case(pipeline, case)
        rows.append(row)
        mark = "ok " if row["routed_correctly"] else "!! "
        print(
            f"{mark}{row['expected']:<28} -> {row['outcome']:<26} {row['seconds']:>5}s  {case['q'][:46]}"
        )

    print()
    results = score(rows, urls)
    for name, value in results.items():
        print(f"  {name:<42} {value}")

    if args.json:
        print(json.dumps(rows, indent=1))
    if args.write_samples:
        write_samples(rows)

    failed = [r for r in rows if not r["routed_correctly"]]
    return 1 if results["SC-2 advice answered (must be 0)"] or len(failed) > 2 else 0


if __name__ == "__main__":
    sys.exit(main())
