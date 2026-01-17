# ArXiv Sync

A lightweight, standalone service to sync arXiv papers to Zilliz Cloud vector database.

## Features

- **Continuous Sync**: Automatically syncs new papers as they appear on arXiv
- **Historical Backfill**: On startup, catches up any missed dates
- **Differential Sync**: Only processes new papers (skips existing ones)
- **Concurrent Embedding**: Parallel embedding generation for efficiency
- **Automatic Retry**: Built-in retry logic for API calls
- **Minimal Dependencies**: Only requires `arxiv`, `aiohttp`, `httpx`, `python-dotenv`

## Architecture

```
arxiv-sync/
├── src/
│   ├── __init__.py
│   ├── main.py              # Entry point
│   ├── config.py            # Configuration management
│   ├── logger.py            # Simple logging
│   ├── models.py            # ArxivPaper data model
│   ├── arxiv_fetcher.py     # ArXiv API client
│   ├── embedding_client.py  # Embedding API client
│   ├── database.py          # Zilliz Cloud client
│   └── sync_service.py      # Core sync logic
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
# Clone the project
git clone <your-repo-url>
cd arxiv-sync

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

Required environment variables:

| Variable | Description |
|----------|-------------|
| `ZILLIZ_TOKEN` | Zilliz Cloud API token (or `ARXIV_DATABASE_TOKEN`) |
| `EMBEDDING_API_KEY` | Embedding API key (or `QZ_API_KEY`) |
| `EMBEDDING_BASE_URL` | Embedding API base URL (or `QWEN3_EMBEDDING_8B_URL`) |
| `EMBEDDING_MODEL_NAME` | Embedding model name (or `QWEN3_EMBEDDING_8B_NAME`) |

Optional settings:

| Variable | Default | Description |
|----------|---------|-------------|
| `SYNC_INTERVAL_MINUTES` | 15 | How often to check for new papers |
| `ROLLBACK_DAYS` | 7 | Days to look back for missed papers |
| `EMBEDDING_CONCURRENCY` | 8 | Parallel embedding requests |
| `DB_BATCH_SIZE` | 64 | Papers per database batch |

## Usage

### Run Continuous Sync Service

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

### With Log File

```bash
python -m src.main --log-file sync.log
```

## How It Works

### Sync Flow

1. **Startup**: Query database for the latest paper date
2. **Historical Sync**: Fetch and process all dates from `(latest_date - 7 days)` to today
3. **Continuous Monitor**: Check for new papers every 15 minutes
4. **New Day Detection**: When a new calendar day starts, go back to step 2

### Bug Fix: New Day Detection

The original service had a bug where papers from new days weren't detected. This was because:
- The `today` variable was cached at the start of the monitoring loop
- When midnight passed, the service kept monitoring the old date

**Fix**: The service now re-evaluates the current date on each monitoring iteration and triggers a new sync cycle when the day changes.

### Paper Processing

For each date:
1. Fetch all papers from arXiv API
2. Check which papers already exist in database (by ID)
3. Generate embeddings only for new papers
4. Upsert to Zilliz Cloud in batches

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

```bash
sudo systemctl enable arxiv-sync
sudo systemctl start arxiv-sync
```

### Using Docker

```dockerfile
FROM python:3.11-slim

WORKDIR /app
COPY . .

RUN pip install --no-cache-dir -e .

CMD ["python", "-m", "src.main"]
```

```bash
docker build -t arxiv-sync .
docker run -d --env-file .env arxiv-sync
```

## Monitoring

The service logs all operations with timestamps. Key log messages:

- `Fetched N papers for YYYY-MM-DD`: Papers retrieved from arXiv
- `Generated N/M embeddings`: Embedding success rate
- `Upserted N papers`: Papers saved to database
- `New day: YYYY-MM-DD`: Day change detected

## Troubleshooting

### No Papers Being Fetched

- ArXiv data typically has a 1-2 day delay
- Check if the date query is correct in logs

### Embedding Failures

- Check API key and base URL
- Verify embedding dimension matches (default: 4096)

### Database Errors

- Verify Zilliz token is correct
- Check collection exists and schema matches

## License

MIT
