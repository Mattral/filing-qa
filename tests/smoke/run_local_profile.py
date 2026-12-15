"""Smoke test for FILING_QA_PROFILE=local, installed with `filing-qa[local]` only.

Expects an OpenAI-compatible server at the preset's http://localhost:11434/v1 (in CI the
stub from tests/smoke/stub_openai.py; locally, Ollama works too). Steps, each in a
separate process so the on-disk store has to carry the data across:

1. `filing-qa doctor` exits 0 (everything configured can run).
2. `filing-qa ingest` the two-page fixture PDF.
3. A fresh process creates the pipeline and checks that retrieval returns the page-2
   operating cash flow passage cited to smoke_filing.pdf page 2, and that a query
   returns an answer with that source.

Usage: FILING_QA_PROFILE=local python tests/smoke/run_local_profile.py
Exits non-zero with a message on the first failed check.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "smoke_filing.pdf"
QUESTION = "What was the operating cash flow in the third quarter of 2023?"
EXPECTED = "Operating cash flow was 3,308 million dollars"

CHECK_IN_FRESH_PROCESS = f"""
import asyncio, json
from filing_qa.pipeline import create_pipeline

async def main():
    pipeline = await create_pipeline()
    retrieved = await pipeline.retrieve({QUESTION!r}, top_k=3)
    answer = await pipeline.query({QUESTION!r}, top_k=3)
    print(json.dumps({{"retrieved": retrieved, "answer": answer.get("answer"),
                      "sources": answer.get("sources")}}, default=str))

asyncio.run(main())
"""


def fail(message: str, detail: object = None) -> None:
    print(f"LOCAL PROFILE SMOKE FAIL: {message}")
    if detail is not None:
        print(detail if isinstance(detail, str) else json.dumps(detail, indent=2, default=str))
    sys.exit(1)


def run(args: list) -> subprocess.CompletedProcess:
    return subprocess.run(args, capture_output=True, text=True, env=os.environ.copy())


def main() -> None:
    if os.environ.get("FILING_QA_PROFILE") != "local":
        fail("set FILING_QA_PROFILE=local")

    doctor = run(["filing-qa", "doctor"])
    if doctor.returncode != 0:
        fail("filing-qa doctor reported problems", doctor.stdout + doctor.stderr)
    print("doctor ok")

    ingest = run(["filing-qa", "ingest", str(FIXTURE), "--no-vision"])
    if ingest.returncode != 0:
        fail("filing-qa ingest failed", ingest.stdout + ingest.stderr)
    print("ingest ok")

    check = run([sys.executable, "-c", CHECK_IN_FRESH_PROCESS])
    if check.returncode != 0:
        fail("query process failed", check.stdout + check.stderr)
    result = json.loads(check.stdout.strip().splitlines()[-1])

    chunks = result["retrieved"].get("chunks") or []
    if not chunks or EXPECTED not in chunks[0]["text"]:
        fail("top retrieved chunk is not the operating cash flow passage", result["retrieved"])
    top = chunks[0]
    if top["document"] != FIXTURE.name or top["page"] != 2:
        fail(f"wrong citation: {top['document']!r} page {top['page']!r}", top)
    print(f"retrieve ok: {top['document']} p.{top['page']}")

    if not (result["answer"] or "").strip():
        fail("query returned no answer", result)
    if not any(s.get("document") == FIXTURE.name and s.get("page") == 2 for s in result["sources"]):
        fail("query sources do not cite smoke_filing.pdf page 2", result)
    print("query ok")
    print("LOCAL PROFILE SMOKE OK")


if __name__ == "__main__":
    main()
