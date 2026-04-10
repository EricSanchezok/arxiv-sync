"""Tests for sync lifecycle and fetch failure handling."""

from datetime import datetime
from types import SimpleNamespace

import arxiv
import pytest

from src.arxiv_fetcher import (
    ArxivFetcher,
    ArxivRateLimitError,
    ArxivTransientError,
    FetchOutcome,
)
from src.config import Config
from src.database import ZillizDatabase
from src.models import ArxivPaper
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


def make_result(entry_id: str = "http://arxiv.org/abs/2501.00001v1"):
    """Build a minimal arxiv-like result object for model conversion."""
    return SimpleNamespace(
        entry_id=entry_id,
        title="Example title",
        authors=[SimpleNamespace(name="Author One")],
        categories=["cs.AI"],
        summary="Example summary",
        published=datetime(2025, 1, 1),
        updated=datetime(2025, 1, 1),
        pdf_url="http://arxiv.org/pdf/2501.00001v1.pdf",
        doi=None,
    )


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

    monkeypatch.setattr(service.fetcher, "fetch_papers_with_metadata", fail_fetch)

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
    assert fetcher.retry_count == 2
    assert fetcher.retry_backoff_seconds == 30
    assert fetcher.retry_backoff_max_seconds == 300


def test_arxiv_fetcher_builds_minute_precision_date_query():
    """Fetcher should build the submittedDate query with minute precision."""
    fetcher = ArxivFetcher()

    query = fetcher._build_date_query(
        datetime(2025, 1, 1, 0, 0),
        datetime(2025, 1, 2, 0, 0),
    )

    assert query == "submittedDate:[202501010000 TO 202501020000]"


@pytest.mark.asyncio
async def test_arxiv_fetcher_retries_rate_limits_then_recovers(monkeypatch):
    """Fetcher should retry HTTP 429 and report recovery metadata."""
    fetcher = ArxivFetcher(
        retry_count=2, retry_backoff_seconds=1, retry_backoff_max_seconds=4
    )
    attempts = {"count": 0}

    def fake_fetch(search):
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise arxiv.HTTPError("http://test", 0, 429)
        return [make_result()]

    async def no_wait(target_label):
        return None

    monkeypatch.setattr(fetcher, "_fetch_results", fake_fetch)
    monkeypatch.setattr(fetcher, "_wait_for_cooldown", no_wait)

    outcome = await fetcher.fetch_papers_with_metadata(datetime(2025, 1, 1))

    assert outcome.attempts == 2
    assert outcome.rate_limited is True
    assert outcome.transient_failure is False
    assert len(outcome.papers) == 1


@pytest.mark.asyncio
async def test_arxiv_fetcher_raises_rate_limit_after_retry_budget(monkeypatch):
    """Fetcher should raise a typed rate-limit error after exhausting retries."""
    fetcher = ArxivFetcher(
        retry_count=1, retry_backoff_seconds=1, retry_backoff_max_seconds=4
    )

    def always_rate_limited(search):
        raise arxiv.HTTPError("http://test", 0, 429)

    async def no_wait(target_label):
        return None

    monkeypatch.setattr(fetcher, "_fetch_results", always_rate_limited)
    monkeypatch.setattr(fetcher, "_wait_for_cooldown", no_wait)

    with pytest.raises(ArxivRateLimitError) as exc_info:
        await fetcher.fetch_papers_with_metadata(datetime(2025, 1, 1))

    assert exc_info.value.attempts == 2


@pytest.mark.asyncio
async def test_arxiv_fetcher_raises_transient_error_after_empty_pages(monkeypatch):
    """Fetcher should classify repeated empty pages as transient failures."""
    fetcher = ArxivFetcher(
        retry_count=1, retry_backoff_seconds=1, retry_backoff_max_seconds=4
    )

    def always_empty(search):
        raise arxiv.UnexpectedEmptyPageError("http://test", 0, SimpleNamespace())

    async def no_wait(target_label):
        return None

    monkeypatch.setattr(fetcher, "_fetch_results", always_empty)
    monkeypatch.setattr(fetcher, "_wait_for_cooldown", no_wait)

    with pytest.raises(ArxivTransientError) as exc_info:
        await fetcher.fetch_papers_with_metadata(datetime(2025, 1, 1))

    assert exc_info.value.attempts == 2


def test_arxiv_fetcher_fetch_results_surfaces_errors():
    """Fetcher should not swallow arXiv client failures as empty results."""
    fetcher = ArxivFetcher()

    class FailingClient:
        def results(self, search):
            raise arxiv.UnexpectedEmptyPageError("http://test", 0, SimpleNamespace())

    fetcher._client = FailingClient()

    with pytest.raises(arxiv.UnexpectedEmptyPageError):
        fetcher._fetch_results(SimpleNamespace())


@pytest.mark.asyncio
async def test_process_date_records_recovered_fetch_attempts(monkeypatch):
    """SyncService should preserve fetch retry metadata after successful recovery."""
    config = Config(zilliz_token="token", siliconflow_api_key="key")
    service = SyncService(config)

    async def fetch_outcome(target_date):
        return FetchOutcome(
            papers=[ArxivPaper(id="2501.00001", title="Example")],
            attempts=2,
            rate_limited=True,
        )

    async def get_existing_ids(paper_ids):
        return set()

    async def generate_embeddings(papers):
        return [(papers[0], [0.1, 0.2])]

    async def save_to_database(papers_with_embeddings):
        return 1

    monkeypatch.setattr(service.fetcher, "fetch_papers_with_metadata", fetch_outcome)
    monkeypatch.setattr(service.database, "get_existing_ids", get_existing_ids)
    monkeypatch.setattr(service, "_generate_embeddings", generate_embeddings)
    monkeypatch.setattr(service, "_save_to_database", save_to_database)

    day_stats = await service._process_date(datetime(2025, 1, 1))

    assert day_stats.fetch_attempts == 2
    assert day_stats.rate_limited is True
    assert day_stats.saved == 1
    assert service.stats.arxiv_retry_attempts == 1


@pytest.mark.asyncio
async def test_process_date_records_rate_limit_failures(monkeypatch):
    """SyncService should track terminal rate-limit failures explicitly."""
    config = Config(zilliz_token="token", siliconflow_api_key="key")
    service = SyncService(config)

    async def fail_fetch(target_date):
        raise ArxivRateLimitError("rate limited", attempts=3)

    monkeypatch.setattr(service.fetcher, "fetch_papers_with_metadata", fail_fetch)

    day_stats = await service._process_date(datetime(2025, 1, 1))

    assert day_stats.fetch_attempts == 3
    assert day_stats.rate_limited is True
    assert day_stats.error == "rate limited"
    assert service.stats.arxiv_rate_limits == 1
    assert service.stats.arxiv_retry_attempts == 2


@pytest.mark.asyncio
async def test_process_date_records_transient_failures(monkeypatch):
    """SyncService should track terminal transient failures explicitly."""
    config = Config(zilliz_token="token", siliconflow_api_key="key")
    service = SyncService(config)

    async def fail_fetch(target_date):
        raise ArxivTransientError("temporary failure", attempts=2)

    monkeypatch.setattr(service.fetcher, "fetch_papers_with_metadata", fail_fetch)

    day_stats = await service._process_date(datetime(2025, 1, 1))

    assert day_stats.fetch_attempts == 2
    assert day_stats.transient_failure is True
    assert day_stats.error == "temporary failure"
    assert service.stats.arxiv_transient_failures == 1
    assert service.stats.arxiv_retry_attempts == 1
