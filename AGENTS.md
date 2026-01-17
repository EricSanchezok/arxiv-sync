# AGENTS.md - ArXiv Sync Service

This file provides guidance for AI coding agents working in this repository.

## Project Overview

A lightweight async Python service that syncs arXiv papers to Zilliz Cloud vector database. Uses `aiohttp`, `httpx`, and the `arxiv` library. The service runs continuously, fetching papers, generating embeddings, and storing them with vector search capability.

## Build & Run Commands

This project uses a conda environment named `arxiv-sync` with Python 3.11.

```bash
# Using conda environment (recommended)
~/miniconda3/envs/arxiv-sync/bin/pip install -e ".[dev]"
~/miniconda3/envs/arxiv-sync/bin/python -m src.main --once

# Or if conda is activated
conda activate arxiv-sync
pip install -e ".[dev]"
python -m src.main

# Run continuous sync service
python -m src.main

# Run single sync cycle (useful for testing)
python -m src.main --once

# Run with log file
python -m src.main --log-file sync.log
```

## Testing

```bash
# Run all tests
~/miniconda3/envs/arxiv-sync/bin/pytest tests/ -v

# Run a single test file
~/miniconda3/envs/arxiv-sync/bin/pytest tests/test_models.py -v

# Run a single test function
~/miniconda3/envs/arxiv-sync/bin/pytest tests/test_models.py::test_arxiv_paper_creation -v

# Or if conda is activated
pytest tests/ -v
pytest tests/test_models.py -v
pytest tests/test_models.py::test_arxiv_paper_creation -v
```

Note: Tests require `pytest` and `pytest-asyncio` from dev dependencies.

## Code Style Guidelines

### Formatting & Structure

- **Line length**: ~88 characters (Black default), but flexible for readability
- **Quotes**: Double quotes for strings
- **Trailing commas**: Use in multi-line structures
- **Indentation**: 4 spaces (standard Python)

### Imports

Order imports in three groups, separated by blank lines:
1. Standard library (`asyncio`, `datetime`, `typing`)
2. Third-party packages (`aiohttp`, `httpx`, `arxiv`)
3. Local imports (`.models`, `.config`, `.logger`)

```python
import asyncio
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Set

import aiohttp
import httpx

from .config import Config
from .logger import get_logger
from .models import ArxivPaper
```

### Type Hints

- **Always use type hints** for function signatures
- Use `Optional[T]` for nullable types (not `T | None` for Python 3.10 compat)
- Use `List`, `Dict`, `Set`, `Tuple` from `typing` module
- Return types should be explicit

```python
async def fetch_papers_for_date(self, target_date: datetime) -> List[ArxivPaper]:
    ...

def validate(self) -> list[str]:  # Built-in generics OK for simple cases
    ...
```

### Naming Conventions

- **Classes**: PascalCase (`SyncService`, `ArxivPaper`, `ZillizDatabase`)
- **Functions/methods**: snake_case (`fetch_papers_for_date`, `get_embedding`)
- **Variables**: snake_case (`paper_ids`, `target_date`, `max_retries`)
- **Constants**: UPPER_SNAKE_CASE (in config context)
- **Private methods**: Single underscore prefix (`_make_request`, `_fetch_results`)
- **Module-level loggers**: Use `get_logger("ClassName")` pattern

### Async Patterns

- Use `async/await` for all I/O operations
- Use `asyncio.Semaphore` for concurrency control
- Use `asyncio.gather()` for parallel operations
- Wrap sync libraries with `asyncio.to_thread()` when needed

```python
# Concurrency control
semaphore = asyncio.Semaphore(self.config.embedding_concurrency)
async with semaphore:
    result = await self.client.request(...)

# Parallel execution
tasks = [process_item(item) for item in items]
results = await asyncio.gather(*tasks, return_exceptions=True)

# Sync to async wrapper
results = await asyncio.to_thread(self._sync_method, args)
```

### Error Handling

- Use try/except at appropriate boundaries (API calls, batch operations)
- Log errors with context: `self.logger.error(f"Failed to {action}: {e}")`
- Return empty collections or `None` on failure rather than raising (for resilience)
- Implement retry logic with exponential backoff for network operations

```python
async def get_embedding(self, text: str) -> Optional[List[float]]:
    try:
        response = await self._request_with_retry(text)
        # ... process response
        return embedding
    except Exception as e:
        self.logger.error(f"Failed to get embedding: {e}")
        return None
```

### Dataclasses

- Use `@dataclass` for data models and configuration
- Provide sensible defaults
- Use `field(default_factory=list)` for mutable defaults
- Add factory methods: `from_env()`, `from_dict()`, `from_arxiv_result()`

```python
@dataclass
class ArxivPaper:
    id: str
    title: str = ""
    authors: List[str] = field(default_factory=list)
    published_date: Optional[datetime] = None
```

### Docstrings

- Use triple-quoted docstrings for modules, classes, and public methods
- Keep docstrings concise but informative
- Document Args/Returns for complex functions

```python
async def upsert_papers(
    self, papers: List[ArxivPaper], embeddings: List[List[float]]
) -> int:
    """
    Upsert papers with embeddings to database.

    Args:
        papers: List of ArxivPaper objects
        embeddings: List of embedding vectors

    Returns:
        Number of successfully upserted papers
    """
```

### Logging

- Use the custom `Logger` class via `get_logger("ComponentName")`
- Log levels: `debug` (verbose), `info` (operations), `warning` (recoverable), `error` (failures)
- Include context in log messages

```python
self.logger = get_logger("SyncService")
self.logger.info(f"Fetched {len(papers)} papers for {date}")
self.logger.warning(f"Retry {attempt}/{max_retries} after {delay}s: {e}")
self.logger.error(f"Failed to upsert papers: {e}")
```

## Architecture Notes

- **Entry point**: `src/main.py` - CLI args, config loading, service startup
- **Core logic**: `src/sync_service.py` - Orchestrates fetch/embed/store cycle
- **Data model**: `src/models.py` - `ArxivPaper` dataclass with serialization
- **External APIs**: `src/arxiv_fetcher.py`, `src/embedding_client.py`, `src/database.py`
- **Config**: `src/config.py` - Environment-based configuration with validation
- **Logging**: `src/logger.py` - Singleton logger instances per component

## Environment Variables

Required variables (set in `.env` file):
- `ZILLIZ_TOKEN` - Zilliz Cloud API token
- `EMBEDDING_API_KEY` - Embedding service API key
- `EMBEDDING_BASE_URL` - Embedding API endpoint
- `EMBEDDING_MODEL_NAME` - Model identifier

Do NOT commit `.env` files. Use `.env.example` as template.
