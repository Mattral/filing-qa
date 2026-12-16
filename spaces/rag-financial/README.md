---
title: Filing Q&A
emoji: 🏦
colorFrom: indigo
colorTo: blue
sdk: gradio
sdk_version: 6.33.1
app_file: app.py
pinned: true
python_version: "3.11"
license: mit
short_description: Ask a 10-K or 10-Q a question, get answers with page citations
hf_oauth: true
hf_oauth_scopes:
  - inference-api
tags:
  - finance
  - rag
  - document-question-answering
  - gradio
---

# Filing Q&A

Ask a question about a 10-K, 10-Q or earnings report and get an answer with the passages
and pages it is based on. This Space runs the open-source
[filing-qa](https://github.com/Mattral/filing-qa) package.

## How to use it

1. Upload a PDF (up to 80 pages), or click **Use sample report** for a short demonstration file.
2. Ask a question.
3. **Without signing in**, you get the passages that search found, with page numbers.
   **Signed in with Hugging Face**, you also get a written answer.

## Who pays for the model calls

Answers and chart descriptions run on
[Hugging Face Inference Providers](https://huggingface.co/docs/inference-providers/index)
with **your own** Hugging Face account, through "Sign in with Hugging Face". Free accounts
get monthly credits. The Space has no token of its own, so it never pays for, or falls back
to, anyone else's account. Search and indexing run inside the Space and cost nothing.

## What it does

- **Parsing:** the PDF's text layer, split per page (pypdf). Scanned pages and table
  structure need the `quality` setup of the package on your own machine.
- **Search:** embeddings (`BAAI/bge-small-en-v1.5`, in the Space) and BM25 keyword search,
  fused with Reciprocal Rank Fusion.
- **Answers:** `openai/gpt-oss-120b` by default, with citations to file and page.
- **Number check:** numbers in the answer that do not appear in the passages are flagged.
  This does not catch a real number used for the wrong thing, and correct derived figures
  are flagged too.
- **Charts (optional):** a vision model describes images in the PDF so they can be searched.
  One call per image, billed to your account.

A research prototype: check answers against the filing before relying on them.

## Privacy

Each browser session has its own space: other visitors cannot search or see your document,
and reloading the page starts a new, empty session.
Documents are kept in memory until the Space restarts and are not written to permanent
storage. Your Hugging Face token is used only for your own requests and is not stored.

## Run it yourself

The same package runs on your machine, free with local models, or with your own Hugging Face
token: see [Choose your setup](https://github.com/Mattral/filing-qa/blob/main/docs/choose-your-setup.md).

## License

MIT
