"""Tests for sync lifecycle and fetch failure handling."""

from datetime import datetime
from types import SimpleNamespace

import arxiv
import pytest

from src.arxiv_fetcher import ArxivFetcher
from src.config import Config
from src.database import ZillizDatabase
from src.sync_service import SyncService


class DummySession:
    """Minimal session stub for close testing."""

    def __init__(self):
        self.closed = False

    async def close(self):
        self.closed = True


class ClosableResource:
    """Minimal async-close resource stub."""

    def __init__(self):
        self.closed = False

    async def close(self):
        self.closed = True


async def test_zilliz_database_close_closes_shared_session():
    """Database close should close and clear the shared session."""
    database = ZillizDatabase(base_url="http://test", token="token")
    session = DummySession()
    database._session = session

    await database.close()

    assert session.closed is True
    assert database._session is None


async def test_sync_service_close_closes_dependencies():
    """SyncService close should close owned dependencies."""
    config = Config(zilliz_token="token", siliconflow_api_key="key")
    service = SyncService(config)
    fetcher = ClosableResource()
    database = ClosableResource()
    service.fetcher = fetcher
    service.database = database

    await service.close()

    assert fetcher.closed is True
    assert database.closed is True


async def test_sync_service_close_is_idempotent():
    """SyncService close should be safe to call multiple times."""
    config = Config(zilliz_token="token", siliconflow_api_key="key")
    service = SyncService(config)
    fetcher = ClosableResource()
    database = ClosableResource()
    service.fetcher = fetcher
    service.database = database

    await service.close()
    await service.close()

    assert fetcher.closed is True
    assert database.closed is True


async def test_process_date_records_fetch_failure(monkeypatch):
    """Fetch failures should be recorded as errors, not empty days."""
    config = Config(zilliz_token="token", siliconflow_api_key="key")
    service = SyncService(config)

    async def fail_fetch(target_date):
        raise RuntimeError("rate limited")

    monkeypatch.setattr(service.fetcher, "fetch_papers_for_date", fail_fetch)

    day_stats = await service._process_date(datetime(2025, 1, 1))

    assert day_stats.fetched == 0
    assert day_stats.saved == 0
    assert day_stats.error == "rate limited"


def test_arxiv_fetcher_uses_policy_friendly_defaults():
    """Fetcher defaults should match arXiv guidance and library defaults."""
    fetcher = ArxivFetcher()

    assert fetcher._client.page_size == 100
    assert fetcher._client.delay_seconds == 3.0
    assert fetcher._client.num_retries == 3


def test_arxiv_fetcher_builds_minute_precision_date_query():
    """Fetcher should build the submittedDate query with minute precision."""
    fetcher = ArxivFetcher()

    query = fetcher._build_date_query(
        datetime(2025, 1, 1, 0, 0),
        datetime(2025, 1, 2, 0, 0),
    )

    assert query == "submittedDate:[202501010000 TO 202501020000]"


def test_arxiv_fetcher_fetch_results_surfaces_errors():
    """Fetcher should not swallow arXiv client failures as empty results."""
    fetcher = ArxivFetcher()

    class FailingClient:
        def results(self, search):
            raise arxiv.UnexpectedEmptyPageError("http://test", 0, SimpleNamespace())

    fetcher._client = FailingClient()

    with pytest.raises(arxiv.UnexpectedEmptyPageError):
        fetcher._fetch_results(SimpleNamespace())
