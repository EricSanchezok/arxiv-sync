"""
ArXiv Fetcher - Fetch papers from arXiv API.
"""

import asyncio
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import List, Optional

import arxiv

from .logger import get_logger
from .models import ArxivPaper


@dataclass
class FetchOutcome:
    """Result of a single fetch attempt series."""

    papers: List[ArxivPaper]
    attempts: int
    rate_limited: bool = False
    transient_failure: bool = False


class ArxivFetchError(RuntimeError):
    """Base error for arXiv fetch failures."""

    def __init__(self, message: str, attempts: int):
        super().__init__(message)
        self.attempts = attempts


class ArxivRateLimitError(ArxivFetchError):
    """Raised when arXiv responds with HTTP 429."""


class ArxivTransientError(ArxivFetchError):
    """Raised for transient arXiv API failures worth retrying."""


class ArxivFetcher:
    """Fetch papers from arXiv API with explicit retry and backoff behavior."""

    def __init__(
        self,
        page_size: int = 100,
        delay_seconds: float = 3.0,
        num_retries: int = 3,
        retry_count: int = 2,
        retry_backoff_seconds: int = 30,
        retry_backoff_max_seconds: int = 300,
    ):
        self.logger = get_logger("ArxivFetcher")
        self.page_size = page_size
        self.delay_seconds = delay_seconds
        self.num_retries = num_retries
        self.retry_count = retry_count
        self.retry_backoff_seconds = retry_backoff_seconds
        self.retry_backoff_max_seconds = retry_backoff_max_seconds
        self._client = self._build_client()
        self._cooldown_until: Optional[datetime] = None

    async def fetch_papers_for_date(self, target_date: datetime) -> List[ArxivPaper]:
        """
        Fetch all papers submitted on a specific date.

        Args:
            target_date: The date to fetch papers for

        Returns:
            List of ArxivPaper objects
        """
        outcome = await self.fetch_papers_with_metadata(target_date)
        return outcome.papers

    async def fetch_papers_with_metadata(self, target_date: datetime) -> FetchOutcome:
        """Fetch papers for a date and return retry/backoff metadata."""
        start_date = target_date.replace(hour=0, minute=0, second=0, microsecond=0)
        end_date = start_date + timedelta(days=1)
        query = self._build_date_query(start_date, end_date)
        target_label = target_date.strftime("%Y-%m-%d")

        self.logger.info(f"Fetching papers for {target_label}")

        search = arxiv.Search(
            query=query,
            sort_by=arxiv.SortCriterion.SubmittedDate,
            sort_order=arxiv.SortOrder.Ascending,
        )

        last_error: Optional[Exception] = None
        attempts = 0
        saw_rate_limit = False
        saw_transient_failure = False
        for attempt in range(self.retry_count + 1):
            attempts = attempt + 1
            await self._wait_for_cooldown(target_label)
            try:
                results = await asyncio.to_thread(self._fetch_results, search)
                papers = self._to_papers(results)
                self._clear_cooldown()
                self.logger.info(f"Fetched {len(papers)} papers for {target_label}")
                return FetchOutcome(
                    papers=papers,
                    attempts=attempts,
                    rate_limited=saw_rate_limit,
                    transient_failure=saw_transient_failure,
                )
            except arxiv.HTTPError as error:
                last_error = error
                if error.status == 429:
                    saw_rate_limit = True
                    if attempt >= self.retry_count:
                        raise ArxivRateLimitError(
                            f"arXiv rate limited request for {target_label} after {attempts} attempts",
                            attempts=attempts,
                        ) from error
                    delay = self._schedule_backoff(attempt)
                    self.logger.warning(
                        f"arXiv rate limited request for {target_label}; retrying in {delay}s "
                        f"({attempts}/{self.retry_count + 1})"
                    )
                    continue

                saw_transient_failure = True
                if attempt >= self.retry_count:
                    raise ArxivTransientError(
                        f"arXiv HTTP {error.status} for {target_label} after {attempts} attempts",
                        attempts=attempts,
                    ) from error
                delay = self._schedule_backoff(attempt)
                self.logger.warning(
                    f"Transient arXiv HTTP {error.status} for {target_label}; retrying in {delay}s "
                    f"({attempts}/{self.retry_count + 1})"
                )
            except arxiv.UnexpectedEmptyPageError as error:
                last_error = error
                saw_transient_failure = True
                if attempt >= self.retry_count:
                    raise ArxivTransientError(
                        f"arXiv returned an unexpectedly empty page for {target_label} "
                        f"after {attempts} attempts",
                        attempts=attempts,
                    ) from error
                delay = self._schedule_backoff(attempt)
                self.logger.warning(
                    f"Unexpected empty arXiv page for {target_label}; retrying in {delay}s "
                    f"({attempts}/{self.retry_count + 1})"
                )

        raise ArxivFetchError(
            f"Failed to fetch papers for {target_label}: {last_error}",
            attempts=attempts,
        )

    async def close(self) -> None:
        """Close resources held by the underlying arxiv client."""
        session = getattr(self._client, "_session", None)
        if session is not None:
            close_method = getattr(session, "close", None)
            if callable(close_method):
                await asyncio.to_thread(close_method)

    def _build_client(self) -> arxiv.Client:
        """Build the underlying arXiv API client."""
        return arxiv.Client(
            page_size=self.page_size,
            delay_seconds=self.delay_seconds,
            num_retries=self.num_retries,
        )

    def _build_date_query(self, start_date: datetime, end_date: datetime) -> str:
        """Build an arXiv submittedDate query for a UTC date range."""
        start_str = start_date.strftime("%Y%m%d%H%M")
        end_str = end_date.strftime("%Y%m%d%H%M")
        return f"submittedDate:[{start_str} TO {end_str}]"

    def _fetch_results(self, search: arxiv.Search) -> List[arxiv.Result]:
        """Synchronous wrapper for arxiv search."""
        return list(self._client.results(search))

    def _to_papers(self, results: List[arxiv.Result]) -> List[ArxivPaper]:
        """Convert arxiv.Result objects to ArxivPaper models."""
        papers = []
        for result in results:
            try:
                paper = ArxivPaper.from_arxiv_result(result)
                papers.append(paper)
            except Exception as error:
                self.logger.warning(f"Failed to process result: {error}")
        return papers

    async def _wait_for_cooldown(self, target_label: str) -> None:
        """Wait until the current cooldown window has elapsed."""
        if self._cooldown_until is None:
            return

        remaining = (self._cooldown_until - datetime.now()).total_seconds()
        if remaining <= 0:
            self._cooldown_until = None
            return

        self.logger.info(
            f"Waiting {int(remaining)}s for arXiv cooldown before fetching {target_label}"
        )
        await asyncio.sleep(remaining)
        self._cooldown_until = None

    def _schedule_backoff(self, attempt: int) -> int:
        """Schedule and return the next backoff duration in seconds."""
        delay = min(
            self.retry_backoff_seconds * (2**attempt),
            self.retry_backoff_max_seconds,
        )
        self._cooldown_until = datetime.now() + timedelta(seconds=delay)
        return delay

    def _clear_cooldown(self) -> None:
        """Clear any active cooldown after a successful fetch."""
        self._cooldown_until = None
