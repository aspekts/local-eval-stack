# Local-Eval-Stack

Self-hosted, OpenAI-compatible LLM inference gateway with an integrated RAG pipeline and automated evaluation harness. Designed to run entirely on constrained edge hardware (Ampere A1, 4 ARM vCPUs, 24 GB RAM).

## Architecture

```
Client
  │
  ▼
nginx (reverse proxy)
  │
  ▼
FastAPI Gateway  ──► llama.cpp (Gemma 4 E4B, port 8090)
  │            └──► llama.cpp (Llama 3.2 3B, port 8091)
  │
  ├── PostgreSQL  (request logging)
  ├── ChromaDB    (vector store for RAG)
  └── MLflow      (experiment tracking)

eval.py CLI ──► Gateway ──► Azure OpenAI (LLM-as-a-judge)
```

## Quick Start

```bash
cp .env.example .env
# Edit .env with your credentials

docker compose up -d
```

The API is then available at `http://localhost/v1/chat/completions` (OpenAI-compatible).

## Endpoints

| Method | Path | Description |
|--------|------|-------------|
| POST | `/v1/chat/completions` | OpenAI-compatible inference |
| POST | `/v1/rag/ingest` | Ingest documents into ChromaDB |
| GET | `/health` | Health check |

### RAG-enabled request

Add `"use_rag": true` to any completions request to inject retrieved context:

```json
{
  "model": "gemma-4-e4b",
  "messages": [{"role": "user", "content": "How much do I get for a home office?"}],
  "use_rag": true
}
```

Response includes a `rag_sources` field with the retrieved chunk metadata.

## Running the Eval Harness

```bash
python eval/eval.py run \
  --model gemma-4-e4b \
  --dataset eval/dataset.jsonl \
  --use-rag \
  --output report.html
```

Opens an MLflow run, scores every sample via Azure OpenAI judge, and writes `report.html`.

## Models

Download GGUF files and place them in `./models/`. Start llama.cpp servers manually or via a script:

```bash
# Gemma 4 E4B (port 8080)
./llama-server -m models/gemma-4-e4b-Q4_K_M.gguf --host 0.0.0.0 --port 8090 --threads 3

# Llama 3.2 3B (port 8081)
./llama-server -m models/llama-3.2-3b-Q4_K_M.gguf --host 0.0.0.0 --port 8091 --threads 3
```

`--threads 3` keeps CPU usage within the 3-thread NFR.

## Development

```bash
pip install -r requirements.txt
pytest tests/ -v
flake8 app/ eval/ tests/ --max-line-length=100
```
