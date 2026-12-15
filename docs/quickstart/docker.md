# Docker Quickstart

```bash
git clone https://github.com/Mattral/filing-qa
cd filing-qa
cp .env.example .env   # set OPENAI_API_KEY
docker compose up -d
curl -X POST http://localhost:8000/api/v1/ingest -H "X-API-Key: dev-key" -F "file=@your_10k.pdf" -F "tenant_id=demo"
curl -X POST http://localhost:8000/api/v1/query -H "X-API-Key: dev-key" -H "Content-Type: application/json" -d '{"query": "What was gross margin?", "tenant_id": "demo"}'
```

With observability: `docker compose --profile observability up -d`
- Grafana: http://localhost:3000  Prometheus: http://localhost:9090  Jaeger: http://localhost:16686

`dev-key` is the `RAG_API_MASTER_KEY` in `docker-compose.yml`. Every API request needs it in the
`X-API-Key` header.
