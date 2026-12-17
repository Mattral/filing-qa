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
short_description: Ask a 10-K or 10-Q a question, get cited answers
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
3. **Without signing in**, you get the passages that search found, with page numbers, and the
   sentences from them that best match your question, quoted as they are (no AI model).
   **Signed in with Hugging Face, or with your own OpenAI or Gemini key**, you also get a
   written answer. If the model call fails (no credits left, key rejected), you still get the
   search results and a note saying why.

## Who pays for the model calls

You do, with your own account; the Space has no key or token of its own, so it never pays
for, or falls back to, anyone else's account. Search and indexing run inside the Space and
cost nothing; reading charts and tables uses your own key.

- **Sign in with Hugging Face:** answers run on
  [Hugging Face Inference Providers](https://huggingface.co/docs/inference-providers/index),
  billed to your Hugging Face account.
- **Your own API key** (above the two steps): answers, and charts and tables if you tick that
  option, from OpenAI or Gemini, billed to that key. It takes precedence over the sign-in for
  answers. The default
  models are the package's OpenAI default and `gemini-flash-latest` (Google's name for its
  current Flash model); you can enter another model name.

## What it does

- **Parsing:** the PDF's text layer, split per page (pypdf). Scanned pages and table
  structure need the `quality` setup of the package on your own machine.
- **Search:** embeddings (`BAAI/bge-small-en-v1.5`, in the Space) and BM25 keyword search,
  fused with Reciprocal Rank Fusion.
- **Answers:** `openai/gpt-oss-120b` on Hugging Face, or the package's default OpenAI or
  Gemini model with your own key, with citations to file and page.
- **Number check:** numbers in the answer that do not appear in the passages are flagged.
  This does not catch a real number used for the wrong thing, and correct derived figures
  are flagged too.
- **Charts and tables (optional, your own key):** pages with many drawn lines and shapes
  (charts, diagrams, ruled tables) are rendered as images and described by the vision model,
  one call per page, at most 20 per upload. The descriptions are searched like the text and
  cited by page. Photos are not sent. How well charts are read has not been measured.

A research prototype: check answers against the filing before relying on them.

## Privacy

Each browser session has its own space: other visitors cannot search or see your document,
and reloading the page starts a new, empty session.
Documents are kept in memory until the Space restarts and are not written to permanent
storage. Your Hugging Face token and any API key you enter are used only for your own
requests: they are not stored or logged, and the key is sent only to its own provider.

## Run it yourself

The same package runs on your machine, free with local models, or with your own Hugging Face
token: see [Choose your setup](https://github.com/Mattral/filing-qa/blob/main/docs/choose-your-setup.md).

## License

MIT
