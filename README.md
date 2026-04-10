# ArXiv Sync

A lightweight service to sync arXiv papers to Zilliz Cloud vector database, with a built-in Search API for agent integration.

## Features

- **Continuous Sync**: Automatically syncs new papers as they appear on arXiv
- **Historical Backfill**: On startup, catches up any missed dates
- **Differential Sync**: Only processes new papers (skips existing ones)
- **Search API**: FastAPI-based search service with semantic search and reranking
- **SiliconFlow Integration**: Uses SiliconFlow API for embeddings and reranking
- **Concurrent Processing**: Parallel embedding generation for efficiency
- **Automatic Retry**: Built-in retry logic for API calls
- **arXiv Backoff Control**: Explicit rate-limit and transient-failure backoff for fetch operations

## Architecture

```
arxiv-sync/
├── src/
│   ├── __init__.py
│   ├── main.py              # Sync service entry point
│   ├── api_app.py           # Search API entry point
│   ├── config.py            # Configuration management
│   ├── logger.py            # Simple logging
│   ├── models.py            # ArxivPaper data model
│   ├── arxiv_fetcher.py     # ArXiv API client
│   ├── siliconflow.py       # SiliconFlow embedding & rerank
│   ├── database.py          # Zilliz Cloud client
│   ├── sync_service.py      # Core sync logic
│   ├── search_service.py    # Search orchestration
│   └── api/
│       ├── __init__.py
│       ├── schemas.py       # API request/response models
│       └── client.py        # Python client for API
├── tests/
├── pyproject.toml
├── .env.example
└── README.md
```

## Installation

### Using Conda (Recommended)

```bash
# Clone the project
git clone <your-repo-url>
cd arxiv-sync

# Create conda environment with Python 3.11
conda create -n arxiv-sync python=3.11
conda activate arxiv-sync

# Install dependencies
pip install -e .

# Install with dev dependencies (for testing)
pip install -e ".[dev]"
```

### Using venv

```bash
# Create virtual environment (requires Python >= 3.10)
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -e .
```

## Configuration

Copy `.env.example` to `.env` and fill in your credentials:

```bash
cp .env.example .env
```

### Required Environment Variables

| Variable | Description |
|----------|-------------|
| `ZILLIZ_TOKEN` | Zilliz Cloud API token (or `ARXIV_DATABASE_TOKEN`) |
| `SILICON_FLOW_API_KEY` | SiliconFlow API key for embeddings and reranking |

### Optional Settings

| Variable | Default | Description |
|----------|---------|-------------|
| `EMBEDDING_MODEL` | `Qwen/Qwen3-Embedding-8B` | Embedding model name |
| `RERANKER_MODEL` | `Qwen/Qwen3-Reranker-8B` | Reranker model name |
| `SILICON_FLOW_EMBEDDING_MAX_CONCURRENCY` | 8 | Parallel embedding requests |
| `SYNC_INTERVAL_MINUTES` | 15 | How often to check for new papers |
| `ROLLBACK_DAYS` | 7 | Days to look back for missed papers |
| `DB_BATCH_SIZE` | 64 | Papers per database batch |
| `ARXIV_PAGE_SIZE` | 100 | Papers requested per arXiv API page |
| `ARXIV_DELAY_SECONDS` | 3.0 | Delay between arXiv API requests |
| `ARXIV_NUM_RETRIES` | 3 | Internal retries used by the `arxiv` client |
| `ARXIV_RETRY_COUNT` | 2 | Additional fetch retries after rate limits or transient API failures |
| `ARXIV_RETRY_BACKOFF_SECONDS` | 30 | Initial backoff before retrying arXiv fetch failures |
| `ARXIV_RETRY_BACKOFF_MAX_SECONDS` | 300 | Maximum arXiv fetch backoff |
| `API_HOST` | `0.0.0.0` | Search API host |
| `API_PORT` | `8000` | Search API port |

## Usage

### Run Sync Service (Continuous)

```bash
# Using Python module
python -m src.main

# Or using the installed command
arxiv-sync
```

### Run Single Sync Cycle

```bash
python -m src.main --once
```

### Run Search API Server

```bash
# Using Python module
python -m src.api_app

# Or using the installed command
arxiv-search-api
```

The API will be available at `http://localhost:8000`. API documentation is available at `http://localhost:8000/docs`.

## Search API

The Search API provides semantic search over the arXiv paper database with optional metadata filtering and reranking.

### Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Lightweight process health check |
| `GET` | `/health/deep` | Deep dependency health check |
| `POST` | `/search` | Search papers (recommended) |
| `GET` | `/search` | Search papers (query params) |

### Search Modes

- **`semantic`**: Pure vector similarity search using query text
- **`metadata`**: Filter-only search (by author, category, date, etc.)
- **`hybrid`**: Combines vector search with metadata filters (default)

### Request Format (POST /search)

```json
{
  "query": "deep learning for natural language processing",
  "authors": ["Yann LeCun"],
  "categories": ["cs.AI", "cs.CL", "cs.LG"],
  "start_date": "2024-01-01",
  "end_date": "2024-12-31",
  "title_keywords": ["transformer"],
  "mode": "hybrid",
  "top_k": 10,
  "rerank": true,
  "include_summary": true
}
```

#### Parameters

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `query` | string | No* | - | Natural language search query |
| `authors` | string[] | No | - | Filter by author names (OR logic) |
| `categories` | string[] | No | - | Filter by arXiv categories (OR logic) |
| `start_date` | string | No | - | Start date (YYYY-MM-DD, inclusive) |
| `end_date` | string | No | - | End date (YYYY-MM-DD, inclusive) |
| `title_keywords` | string[] | No | - | Keywords in title (AND logic) |
| `mode` | string | No | `hybrid` | Search mode: `semantic`, `metadata`, `hybrid` |
| `top_k` | int | No | 10 | Number of results (1-100) |
| `rerank` | bool | No | true | Enable cross-encoder reranking |
| `include_summary` | bool | No | true | Include paper abstracts |

*`query` is required for `semantic` and `hybrid` modes.

### Response Format

```json
{
  "papers": [
    {
      "id": "2401.12345",
      "title": "Example Paper Title",
      "authors": ["Author One", "Author Two"],
      "categories": ["cs.AI", "cs.LG"],
      "published_date": "2024-01-15",
      "summary": "This paper presents...",
      "pdf_url": "https://arxiv.org/pdf/2401.12345",
      "arxiv_url": "https://arxiv.org/abs/2401.12345",
      "score": 0.8523
    }
  ],
  "total": 10,
  "query": "deep learning for natural language processing",
  "mode": "hybrid",
  "reranked": true
}
```

#### Response Fields

| Field | Type | Description |
|-------|------|-------------|
| `papers` | array | List of matching papers |
| `papers[].id` | string | arXiv paper ID |
| `papers[].title` | string | Paper title |
| `papers[].authors` | string[] | List of author names |
| `papers[].categories` | string[] | arXiv categories |
| `papers[].published_date` | string | Publication date (YYYY-MM-DD) |
| `papers[].summary` | string | Paper abstract (if `include_summary=true`) |
| `papers[].pdf_url` | string | URL to PDF |
| `papers[].arxiv_url` | string | URL to arXiv abstract page |
| `papers[].score` | float | Relevance score (higher is better) |
| `total` | int | Number of papers returned |
| `query` | string | Original search query |
| `mode` | string | Search mode used |
| `reranked` | bool | Whether results were reranked |

### Example Requests

#### Semantic Search for AI Papers

```bash
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{
    "query": "transformer attention mechanisms for language models",
    "categories": ["cs.AI", "cs.CL"],
    "top_k": 20
  }'
```

#### Find Papers by Author

```bash
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{
    "authors": ["Yann LeCun"],
    "start_date": "2020-01-01",
    "mode": "metadata",
    "top_k": 10
  }'
```

#### Literature Survey (Comprehensive)

```bash
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{
    "query": "protein structure prediction using deep learning",
    "categories": ["q-bio.BM", "cs.LG"],
    "start_date": "2020-01-01",
    "end_date": "2024-12-31",
    "top_k": 50,
    "rerank": true
  }'
```

#### GET Request (Simple)

```bash
curl "http://localhost:8000/search?query=machine+learning&categories=cs.AI,cs.LG&top_k=5"
```

### Health Checks

Lightweight health check:

```bash
curl http://localhost:8000/health
```

Response:
```json
{
  "status": "healthy",
  "version": "1.0.0",
  "service_initialized": true
}
```

Deep dependency health check:

```bash
curl http://localhost:8000/health/deep
```

Response:
```json
{
  "status": "healthy",
  "version": "1.0.0",
  "service_initialized": true,
  "database_connected": true,
  "embedding_available": true,
  "reranker_available": true
}
```

### Python Client

```python
from src.api.client import ArxivSearchClient, format_results_as_markdown

async def search_papers():
    async with ArxivSearchClient(base_url="http://localhost:8000") as client:
        # Semantic search
        results = await client.search(
            query="transformer attention mechanisms",
            categories=["cs.AI", "cs.CL"],
            top_k=20,
            rerank=True
        )
        
        # Format as markdown for display
        print(format_results_as_markdown(results))
        
        # Convenience methods
        results = await client.search_by_topic("protein folding", years=3)
        results = await client.search_by_author("Geoffrey Hinton")
        results = await client.search_recent(categories=["cs.AI"], days=7)
```

## Deployment

### Using systemd (Linux)

Create `/etc/systemd/system/arxiv-sync.service`:

```ini
[Unit]
Description=ArXiv Sync Service
After=network.target

[Service]
Type=simple
User=your-user
WorkingDirectory=/path/to/arxiv-sync
Environment="PATH=/path/to/arxiv-sync/.venv/bin"
EnvironmentFile=/path/to/arxiv-sync/.env
ExecStart=/path/to/arxiv-sync/.venv/bin/python -m src.main
Restart=always
RestartSec=60

[Install]
WantedBy=multi-user.target
```

For the Search API, create `/etc/systemd/system/arxiv-search-api.service`:

```ini
[Unit]
Description=ArXiv Search API
After=network.target

[Service]
Type=simple
User=your-user
WorkingDirectory=/path/to/arxiv-sync
Environment="PATH=/path/to/arxiv-sync/.venv/bin"
EnvironmentFile=/path/to/arxiv-sync/.env
ExecStart=/path/to/arxiv-sync/.venv/bin/python -m src.api_app
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
```

### Using Docker

```dockerfile
FROM python:3.11-slim

WORKDIR /app
COPY . .

RUN pip install --no-cache-dir -e .

# For sync service
CMD ["python", "-m", "src.main"]

# For search API (uncomment to use)
# CMD ["python", "-m", "src.api_app"]
```

```bash
docker build -t arxiv-sync .

# Run sync service
docker run -d --env-file .env arxiv-sync

# Run search API
docker run -d --env-file .env -p 8000:8000 arxiv-sync python -m src.api_app
```

## Testing

```bash
# Run all tests
pytest tests/ -v

# Run specific test file
pytest tests/test_api.py -v
```

## Troubleshooting

### No Papers Being Fetched

- ArXiv data typically has a 1-2 day delay
- Check if the date query is correct in logs

### Embedding Failures

- Check SiliconFlow API key is correct
- Verify API quota and rate limits

### Database Errors

- Verify Zilliz token is correct
- Check collection exists and schema matches

### Search API Issues

- Check API readiness: `GET /health`
- Check external dependencies in depth: `GET /health/deep`
- Verify `query` is provided for semantic/hybrid modes
- Check date format is YYYY-MM-DD

## License

MIT
