"""Build the committed corpus snapshot from `corpus/sources.yaml`.

    python scripts/ingest.py              # fetch, chunk, write snapshot (no vectors)
    python scripts/ingest.py --embed      # also embed every chunk
    python scripts/ingest.py --only hdfc-flexi-cap-kim

This is the only component that touches the network for content, and it never runs
inside the app: the app reads the snapshot this produces. Run it on a developer
machine, look at the build report, then commit the result.

Three fetch methods, chosen per source in `sources.yaml`:

* `direct` -- plain HTTP. Works for files.hdfcfund.com PDFs and sebi.gov.in.
* `browser` -- Playwright driving the **installed Chrome**, headless. Required for
  www.hdfcfund.com, which answers Playwright's bundled headless-shell with 403 and
  real Chrome with 200, and for groww.in/help, which renders client-side.
* `local` -- a hand-saved file, still cited by its public URL.

The build report is meant to be *read*. A source that 404s, a chunk with a garbled
number, an instruction-like passage in a fetched page: all of these are decisions for
a human, and a curated 24-page corpus makes that a five-minute job.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import sys
import time
from datetime import date
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.corpus.chunking import build_chunks, deduplicate  # noqa: E402
from app.models.schemas import (  # noqa: E402
    DOC_TYPE_PRIORITY,
    Chunk,
    DocType,
    FactType,
    Manifest,
    SchemeId,
    SourceDoc,
)

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "corpus"
INGEST_VERSION = 1

UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/140.0.0.0 Safari/537.36"
)


# --- fetching ---------------------------------------------------------------


def fetch_direct(url: str) -> tuple[int, bytes]:
    import httpx

    with httpx.Client(follow_redirects=True, timeout=90) as client:
        response = client.get(url, headers={"User-Agent": UA})
        return response.status_code, response.content


def fetch_browser(url: str) -> tuple[int, bytes]:
    """Headless, but through the installed Chrome rather than the bundled shell.

    Measured: www.hdfcfund.com returns 403 to Playwright's headless-shell even with a
    desktop user agent and the automation flag disabled, and 200 to real Chrome in
    headless mode. The browser binary is what the site checks, not headlessness.
    """
    from playwright.sync_api import sync_playwright

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            headless=True,
            channel="chrome",
            args=["--disable-blink-features=AutomationControlled"],
        )
        context = browser.new_context(
            user_agent=UA, locale="en-IN", viewport={"width": 1440, "height": 900}
        )
        page = context.new_page()
        try:
            response = page.goto(url, wait_until="domcontentloaded", timeout=90_000)
            page.wait_for_timeout(3500)  # let client-side rendering settle
            status = response.status if response else 0
            body = page.content().encode()
        finally:
            browser.close()
    return status, body


def fetch(doc: dict, attempts: int = 3) -> tuple[int, bytes]:
    """Fetch one source, retrying transient network failures.

    A build takes a couple of minutes and touches two dozen hosts; a dropped
    connection part-way through is a normal event, not a reason to lose the run.
    """
    method = doc.get("fetch_method", "direct")
    if method == "local":
        return 200, (ROOT / doc["local_path"]).read_bytes()

    last: Exception | None = None
    for attempt in range(attempts):
        try:
            if method == "browser":
                return fetch_browser(doc["url"])
            return fetch_direct(doc["url"])
        except Exception as exc:  # noqa: BLE001 -- retried below, reported if final
            last = exc
            if attempt < attempts - 1:
                time.sleep(2 * (attempt + 1))
    raise last  # type: ignore[misc]


# --- extraction -------------------------------------------------------------


def extract_text(raw: bytes, url: str, page_range: list[int] | None) -> str:
    if raw[:4] == b"%PDF" or url.lower().endswith(".pdf"):
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(raw))
        pages = reader.pages
        if page_range:
            first, last = page_range
            pages = pages[first - 1 : last]
        return "\n\n".join(page.extract_text() or "" for page in pages)

    from bs4 import BeautifulSoup

    soup = BeautifulSoup(raw, "lxml")
    for tag in soup(["script", "style", "noscript", "svg"]):
        tag.decompose()
    # Keep block structure: the chunker splits on blank lines, so flattening the
    # whole page into one line would produce one enormous chunk.
    for tag in soup.find_all(["p", "li", "tr", "h1", "h2", "h3", "h4", "div", "section"]):
        tag.append("\n")
    text = soup.get_text(" ")
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n\s*\n\s*\n+", "\n\n", text)


# --- reporting --------------------------------------------------------------

NUMERIC = re.compile(r"\d+(\.\d+)?\s?%|(?:₹|Rs\.?|INR)\s?[\d,]+")


def report_row(doc: SourceDoc, chunks: list[Chunk], status: int, link_only: bool = False) -> str:
    flagged = sum(1 for c in chunks if c.flagged_instruction_like)
    numeric = sum(1 for c in chunks if NUMERIC.search(c.text))
    flag = "ok " if status == 200 and (chunks or link_only) else "!! "
    note = f" INSTRUCTION-LIKE x{flagged}" if flagged else ""
    return (
        f"{flag}{doc.doc_id:<30} {status:<5} chunks={len(chunks):<4} "
        f"numeric={numeric:<4} facts={sorted({f.value for c in chunks for f in c.fact_types})}{note}"
    )


# --- main -------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embed", action="store_true", help="also embed every chunk")
    parser.add_argument("--only", help="build a single doc_id, for iterating")
    parser.add_argument("--sources", default=str(CORPUS / "sources.yaml"))
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="write the snapshot even if some sources failed (default: refuse)",
    )
    args = parser.parse_args()

    spec = yaml.safe_load(Path(args.sources).read_text())
    patterns: list[str] = spec.get("strip_patterns", [])
    entries = [d for d in spec["documents"] if not args.only or d["doc_id"] == args.only]

    docs: list[SourceDoc] = []
    chunks: list[Chunk] = []
    today = date.today()
    failures: list[str] = []

    for entry in entries:
        try:
            status, raw = fetch(entry)
        except Exception as exc:  # noqa: BLE001 -- a build reports failures, per source
            failures.append(f"{entry['doc_id']}: {type(exc).__name__}: {exc}")
            print(f"!! {entry['doc_id']:<30} FETCH FAILED  {exc}")
            continue

        text = extract_text(raw, entry["url"], entry.get("page_range"))
        doc = SourceDoc(
            doc_id=entry["doc_id"],
            url=entry["url"],
            title=entry["title"],
            publisher=entry["publisher"],
            doc_type=DocType(entry["doc_type"]),
            schemes=[SchemeId(s) for s in entry.get("schemes") or []],
            plan=entry.get("plan"),
            fact_types=[FactType(f) for f in entry.get("fact_types") or []],
            fetched_at=today,
            http_status=status,
            content_sha256=hashlib.sha256(raw).hexdigest(),
        )
        doc_chunks = build_chunks(
            doc_id=doc.doc_id,
            text=text,
            doc_schemes=doc.schemes,
            doc_fact_types=doc.fact_types,
            plan=doc.plan,
            patterns=patterns,
        )
        # Only keep chunks that can answer something. An untagged passage is page
        # furniture: it would dilute BM25 and could never be a legitimate citation.
        doc_chunks = [c for c in doc_chunks if c.fact_types]
        docs.append(doc)
        chunks.extend(doc_chunks)
        if status != 200:
            failures.append(f"{doc.doc_id}: HTTP {status}")
        print(report_row(doc, doc_chunks, status, bool(entry.get("link_only"))))

    priority = {
        doc.doc_id: DOC_TYPE_PRIORITY.index(doc.doc_type)
        if doc.doc_type in DOC_TYPE_PRIORITY
        else 99
        for doc in docs
    }
    before = len(chunks)
    chunks = deduplicate(chunks, priority)
    print(f"\nchunks: {before} -> {len(chunks)} after dedupe; documents: {len(docs)}")

    print_coverage(docs, chunks)

    if not 15 <= len(docs) <= 25 and not args.only:
        print(f"!! corpus has {len(docs)} documents; the brief asks for 15-25")

    # A partial build must not overwrite a good corpus. Losing sources to a dropped
    # connection is routine; silently shipping a snapshot with four of the schemes
    # missing is not, and the symptom downstream would be abstains that look like a
    # retrieval bug rather than a build that never finished.
    if failures and not args.allow_partial and not args.only:
        print(
            f"\n!! {len(failures)} source(s) failed; snapshot NOT written."
            " Fix them, or re-run with --allow-partial."
        )
        for failure in failures:
            print(f"   {failure}")
        return 1

    CORPUS.mkdir(exist_ok=True)
    (CORPUS / "snapshot.json").write_text(
        json.dumps(
            {
                "documents": [json.loads(d.model_dump_json()) for d in docs],
                "chunks": [json.loads(c.model_dump_json()) for c in chunks],
            },
            indent=1,
        )
    )
    manifest = Manifest(
        built_at=today, ingest_version=INGEST_VERSION, n_docs=len(docs), n_chunks=len(chunks)
    )

    if args.embed:
        from app.embeddings.encoder import get_encoder

        encoder = get_encoder()
        vectors = encoder.encode([c.text for c in chunks])
        import numpy as np

        array = np.asarray(vectors, dtype="float16")
        np.save(CORPUS / "vectors.f16.npy", array)
        manifest.embedding_model_id = encoder.model_id
        manifest.embedding_dim = int(array.shape[1])
        manifest.vectors_sha256 = hashlib.sha256(array.tobytes()).hexdigest()

        # The .npy stays the portable, hashable source of truth; the FAISS index is
        # built from it so a stale index can always be discarded and regenerated.
        from app.embeddings.vectorstore import build_index, save_index

        index = build_index(array.astype("float32"))
        if index is not None:
            save_index(index, CORPUS)
        print(
            f"embedded {array.shape[0]} chunks with {encoder.model_id} ({array.shape[1]}d)"
            f"{'; wrote index.faiss' if index is not None else '; faiss absent, index skipped'}"
        )

    (CORPUS / "manifest.json").write_text(manifest.model_dump_json(indent=1))
    write_source_list(docs)

    flagged = [c.chunk_id for c in chunks if c.flagged_instruction_like]
    if flagged:
        print(f"\n!! instruction-like text in {len(flagged)} chunk(s): {flagged[:5]}")
    if failures:
        print("\n!! failures:")
        for failure in failures:
            print(f"   {failure}")
    return 1 if failures else 0


def print_coverage(docs: list[SourceDoc], chunks: list[Chunk]) -> None:
    """Print scheme x fact-type coverage.

    The build's real acceptance check. A corpus can fetch cleanly, chunk cleanly, and
    still be unable to answer "what is the ELSS lock-in" -- and the only way to find
    that out is to ask, per scheme, per fact, before anything is built on top.
    """
    facts = [
        FactType.EXPENSE_RATIO,
        FactType.EXIT_LOAD,
        FactType.MIN_INVESTMENT,
        FactType.LOCK_IN,
        FactType.RISKOMETER,
        FactType.BENCHMARK,
    ]
    print("\ncoverage (chunks per scheme x fact):")
    header = "  " + " " * 22 + "".join(f"{f.value[:9]:>11}" for f in facts)
    print(header)
    for scheme in SchemeId:
        counts = []
        for fact in facts:
            n = sum(1 for c in chunks if scheme in c.schemes and fact in c.fact_types)
            counts.append(f"{n if n else '  --':>11}")
        print(f"  {scheme.value:<22}" + "".join(counts))
    shared = [
        f.value
        for f in (FactType.STATEMENT_HOWTO, FactType.TAX_DOC_HOWTO)
        if any(f in c.fact_types for c in chunks)
    ]
    print(f"  platform how-tos: {shared or 'MISSING'}")


def write_source_list(docs: list[SourceDoc]) -> None:
    """Write the two deliverable forms of the source list."""
    with (CORPUS / "sources.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "doc_id",
                "title",
                "publisher",
                "doc_type",
                "url",
                "fetched_at",
                "http_status",
                "sha256",
            ]
        )
        for doc in docs:
            writer.writerow(
                [
                    doc.doc_id,
                    doc.title,
                    doc.publisher.value,
                    doc.doc_type.value,
                    str(doc.url),
                    doc.fetched_at.isoformat(),
                    doc.http_status,
                    (doc.content_sha256 or "")[:16],
                ]
            )

    lines = [
        "# Corpus sources",
        "",
        f"{len(docs)} public pages, fetched {docs[0].fetched_at.isoformat() if docs else ''}.",
        "Official sources only: the AMC, AMFI, SEBI, and the platform's own help centre.",
        "",
        "| # | Source | Publisher | Type | URL |",
        "|:--|:--|:--|:--|:--|",
    ]
    for index, doc in enumerate(docs, start=1):
        lines.append(
            f"| {index} | {doc.title} | {doc.publisher.value} | {doc.doc_type.value} | <{doc.url}> |"
        )
    (CORPUS / "SOURCES.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    sys.exit(main())
