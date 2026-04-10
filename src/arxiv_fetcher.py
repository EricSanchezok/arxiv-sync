"""
ArXiv Fetcher - Fetch papers from arXiv API
"""

import asyncio
from datetime import datetime, timedelta
from typing import List

import arxiv

from .logger import get_logger
from .models import ArxivPaper


class ArxivFetcher:
    """Fetch papers from arXiv API."""

    def __init__(
        self,
        page_size: int = 100,
        delay_seconds: float = 3.0,
        num_retries: int = 3,
    ):
        self.logger = get_logger("ArxivFetcher")
        self._client = arxiv.Client(
            page_size=page_size,
            delay_seconds=delay_seconds,
            num_retries=num_retries,
        )

    async def fetch_papers_for_date(self, target_date: datetime) -> List[ArxivPaper]:
        """
        Fetch all papers submitted on a specific date.

        Args:
            target_date: The date to fetch papers for

        Returns:
            List of ArxivPaper objects
        """
        start_date = target_date.replace(hour=0, minute=0, second=0, microsecond=0)
        end_date = start_date + timedelta(days=1)
        query = self._build_date_query(start_date, end_date)

        self.logger.info(f"Fetching papers for {target_date.strftime('%Y-%m-%d')}")

        search = arxiv.Search(
            query=query,
            sort_by=arxiv.SortCriterion.SubmittedDate,
            sort_order=arxiv.SortOrder.Ascending,
        )

        results = await asyncio.to_thread(self._fetch_results, search)

        papers = []
        for result in results:
            try:
                paper = ArxivPaper.from_arxiv_result(result)
                papers.append(paper)
            except Exception as e:
                self.logger.warning(f"Failed to process result: {e}")

        self.logger.info(
            f"Fetched {len(papers)} papers for {target_date.strftime('%Y-%m-%d')}"
        )
        return papers

    async def close(self) -> None:
        """Close resources held by the underlying arxiv client."""
        session = getattr(self._client, "_session", None)
        if session is not None:
            close_method = getattr(session, "close", None)
            if callable(close_method):
                await asyncio.to_thread(close_method)

    def _build_date_query(self, start_date: datetime, end_date: datetime) -> str:
        """Build an arXiv submittedDate query for a UTC date range."""
        start_str = start_date.strftime("%Y%m%d%H%M")
        end_str = end_date.strftime("%Y%m%d%H%M")
        return f"submittedDate:[{start_str} TO {end_str}]"

    def _fetch_results(self, search: arxiv.Search) -> List[arxiv.Result]:
        """Synchronous wrapper for arxiv search."""
        results = []
        for result in self._client.results(search):
            results.append(result)
        return results
