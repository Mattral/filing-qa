# Local Setup

The quickest local setup is the `local` profile: free, no API key, about 33 MB to install.
It needs [Ollama](https://ollama.com) (or another OpenAI-compatible server).

```bash
git clone https://github.com/Mattral/filing-qa && cd filing-qa
pip install -e ".[local]"
ollama pull nomic-embed-text && ollama pull llama3.1:8b

export FILING_QA_PROFILE=local
filing-qa doctor
filing-qa ingest tesla_10k.pdf
filing-qa query "What was Q3 revenue?" --show-sources
```

For table-aware parsing and OCR, use the `quality` profile; for an HTTP server, Docker. All
options are in [Choose your setup](../choose-your-setup.md).
