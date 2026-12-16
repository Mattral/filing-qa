# Choose your setup

filing-qa runs at very different sizes, from a hosted demo to a Kubernetes deployment.
Pick the row that matches what you want to do; you can move up later without changing code,
only settings.

| You want to… | Setup | Install | Needs running | Download |
|---|---|---|---|---|
| Try it on a filing, no install | [Hugging Face Space](https://huggingface.co/spaces/Mattral/RAG-Financial-Multimodal) | nothing | nothing | – |
| Learn, build on it, or evaluate it on your machine, for free | `local` profile | `pip install -e ".[local]"` | [Ollama](https://ollama.com) (or any OpenAI-compatible server) | about 33 MB |
| Good open models without a GPU or local server | `hf` profile | `pip install -e ".[local]"` | nothing: models run on Hugging Face, billed to your `HF_TOKEN` (free monthly credits) | about 33 MB |
| Better tables and scanned pages, still local | `quality` profile | `pip install -e ".[quality]"` + tesseract | Ollama | about 500 MB (includes CPU torch) |
| Serve a team over HTTP | `server` (Docker) | `docker compose up -d` | Qdrant, Redis (compose starts both), an LLM | Docker image |
| Run on Kubernetes | Helm chart | `helm install … --set config.qdrantUrl=…` | your Qdrant, Redis, an LLM | Docker image |

Download sizes are computed from the wheel sizes in `uv.lock` for Linux x86-64.

## Local, free: the `local` profile

Text-layer PDF parsing (pypdf), Qdrant local mode (a folder, no server), and embeddings and
answers from a local model server. No API key, no Redis, no reranker, no vision calls.

```bash
git clone https://github.com/Mattral/filing-qa && cd filing-qa
pip install -e ".[local]"            # or: uv sync --extra local

ollama pull nomic-embed-text         # embeddings (768 dimensions)
ollama pull llama3.1:8b              # answers

export FILING_QA_PROFILE=local
filing-qa doctor                     # everything configured can run?
filing-qa ingest tesla_10q.pdf
filing-qa query "What was operating cash flow?" --show-sources
```

Limits: pypdf reads the PDF's text layer only. It does not recover table structure, run OCR
on scanned pages, or look at charts; use `quality` for those. Qdrant local mode stores data in
`./data/qdrant` relative to where you run the command, and only one process can use the folder
at a time. To use other models, override single settings, for example
`LLM_CONFIG__MODEL=qwen2.5:7b` or `VECTOR_STORE_CONFIG__EMBEDDING_MODEL=mxbai-embed-large`
with `VECTOR_STORE_CONFIG__EMBEDDING_DIM=1024`.

## Hosted open models: the `hf` profile

Like `local`, but the embeddings and answers come from
[Hugging Face Inference Providers](https://huggingface.co/docs/inference-providers/index)
instead of a model server on your machine. Usage is billed to the account of your
`HF_TOKEN`; free accounts get a small monthly credit, and you can see usage in your
Hugging Face billing settings.

```bash
pip install -e ".[local]"
export HF_TOKEN=hf_...               # https://huggingface.co/settings/tokens, with the
                                     # "Make calls to Inference Providers" permission
export FILING_QA_PROFILE=hf
filing-qa doctor
filing-qa ingest tesla_10q.pdf
filing-qa query "What was operating cash flow?" --show-sources
```

Defaults: answers from `openai/gpt-oss-120b`, embeddings from `BAAI/bge-small-en-v1.5`
(384 dimensions). Chart descriptions are off, because each image is one call; turn them on
with `VISION_CONFIG__ENABLED=true` (model `Qwen/Qwen3-VL-30B-A3B-Instruct`). Any chat
model served by Inference Providers works with `LLM_CONFIG__MODEL`; the router's list is
at `https://router.huggingface.co/v1/models`. `HF_TOKEN` is only sent to
`router.huggingface.co`.

For an app where each user signs in with Hugging Face (as the Space does), set
`HF_TOKEN_SOURCE=request` and run each user's calls with their own token:

```python
from filing_qa.utils.credentials import use_hf_token

with use_hf_token(user_token):
    answer = await pipeline.query(question)
```

In that mode `HF_TOKEN` is never used, so usage is never billed to the deployment's account.

## Local, better parsing: the `quality` profile

unstructured `hi_res` parsing (layout model and OCR, needed for tables and scans), local
sentence-transformers embeddings, a cross-encoder reranker, Qdrant local mode, and answers
from Ollama. Vision calls stay off.

```bash
sudo apt-get install tesseract-ocr poppler-utils     # macOS: brew install tesseract poppler
pip install -e ".[quality]"
ollama pull llama3.1:8b
export FILING_QA_PROFILE=quality
filing-qa doctor
```

The first ingest downloads the layout, embedding and reranker models.

## A server for a team: Docker

```bash
cp .env.example .env
docker compose up -d                 # API on :8000, Qdrant, Redis
```

Configure the LLM in `.env`: an API provider with its key, or a local OpenAI-compatible
server with `LLM_CONFIG__BASE_URL` (for example Ollama or vLLM) and no key. Every API request
needs the `X-API-Key` header with `RAG_API_MASTER_KEY` (`dev-key` in the compose file). See
[Docker deployment](deployment/docker.md).

## Kubernetes

The Helm chart does not deploy Qdrant. Rendering fails until you set `config.qdrantUrl`. The
chart and manifests pass lint and schema checks in CI; they have not been tested on a live
cluster. See [Helm deployment](deployment/helm.md).

## Check any setup

`filing-qa doctor` prints the active profile, what each component resolved to, and anything
that cannot run, with the install command for a missing package. `--offline` skips probing
servers. Any setting in [Configuration](configuration.md) overrides the profile's value.
