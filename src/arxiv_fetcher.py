"""
ArXiv Fetcher - Fetch papers from arXiv API
"""

import asyncio
from datetime import datetime, timedelta
from typing import List

import arxiv

from .models import ArxivPaper
from .logger import get_logger


class ArxivFetcher:
    """Fetch papers from arXiv API."""

    def __init__(self):
        self.logger = get_logger("ArxivFetcher")
        # Optimize for bulk fetching: larger page size, minimal delay
        self._client = arxiv.Client(page_size=500, delay_seconds=1)

    async def fetch_papers_for_date(self, target_date: datetime) -> List[ArxivPaper]:
        """
        Fetch all papers submitted on a specific date.

        Args:
            target_date: The date to fetch papers for

        Returns:
            List of ArxivPaper objects
        """
        # Build query for papers submitted on this date
        start_str = target_date.strftime("%Y%m%d")
        next_day = target_date + timedelta(days=1)
        end_str = next_day.strftime("%Y%m%d")
        query = f"submittedDate:[{start_str} TO {end_str}]"

        self.logger.info(f"Fetching papers for {target_date.strftime('%Y-%m-%d')}")

        try:
            search = arxiv.Search(
                query=query, sort_by=arxiv.SortCriterion.SubmittedDate
            )

            # Run synchronous arxiv client in thread pool
            results = await asyncio.to_thread(
                self._fetch_results, search, max_results=10000
            )

            # Convert to ArxivPaper objects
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

        except Exception as e:
            self.logger.error(f"Failed to fetch papers: {e}")
            return []

    def _fetch_results(
        self, search: arxiv.Search, max_results: int
    ) -> List[arxiv.Result]:
        """Synchronous wrapper for arxiv search."""
        results = []
        try:
            for result in self._client.results(search):
                results.append(result)
                if max_results > 0 and len(results) >= max_results:
                    break
        except arxiv.UnexpectedEmptyPageError:
            pass
        return results
