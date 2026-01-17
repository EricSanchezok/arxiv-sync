"""
Zilliz Database Client - Store and query papers in Zilliz Cloud
"""

import asyncio
from datetime import datetime
from typing import Any, Dict, List, Optional, Set

import aiohttp

from .models import ArxivPaper
from .logger import get_logger


class ZillizDatabase:
    """Client for Zilliz Cloud vector database."""

    def __init__(
        self, base_url: str, token: str, collection_name: str = "arxiv_papers"
    ):
        self.logger = get_logger("ZillizDatabase")
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.collection_name = collection_name

        # API endpoints
        self.endpoints = {
            "upsert": f"{self.base_url}/v2/vectordb/entities/upsert",
            "query": f"{self.base_url}/v2/vectordb/entities/query",
        }

        # HTTP client configuration
        self.timeout = aiohttp.ClientTimeout(total=120, connect=10, sock_read=60)
        self.max_retries = 5
        self.retry_delays = [1, 2, 4, 8, 16]

        self.logger.info(
            f"ZillizDatabase initialized for collection: {collection_name}"
        )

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
        if len(papers) != len(embeddings):
            raise ValueError("Number of papers must match number of embeddings")

        if not papers:
            return 0

        # Convert to database format
        data = [
            paper.to_db_format(embedding)
            for paper, embedding in zip(papers, embeddings)
        ]

        request_data = {"collectionName": self.collection_name, "data": data}

        try:
            response = await self._make_request("upsert", request_data)
            upsert_count = response.get("data", {}).get("upsertCount", len(papers))
            self.logger.info(f"Upserted {upsert_count} papers")
            return upsert_count
        except Exception as e:
            self.logger.error(f"Failed to upsert papers: {e}")
            raise

    async def get_existing_ids(self, paper_ids: List[str]) -> Set[str]:
        """
        Check which paper IDs already exist in database.

        Args:
            paper_ids: List of paper IDs to check

        Returns:
            Set of existing paper IDs
        """
        if not paper_ids:
            return set()

        try:
            filter_expr = f"id in {paper_ids}"
            request_data = {
                "collectionName": self.collection_name,
                "filter": filter_expr,
                "outputFields": ["id"],
                "limit": len(paper_ids),
            }

            response = await self._make_request("query", request_data)
            existing_ids = {item["id"] for item in response.get("data", [])}
            self.logger.debug(
                f"Found {len(existing_ids)} existing papers out of {len(paper_ids)}"
            )
            return existing_ids

        except Exception as e:
            self.logger.error(f"Failed to check existing papers: {e}")
            return set()

    async def get_latest_date(self) -> Optional[datetime]:
        """
        Get the latest published date from the database.

        Returns:
            Latest published date or None if no data
        """
        try:
            current_date = datetime.now()
            current_year = current_date.year
            current_month = current_date.month
            max_timestamp = 0

            # Search from current year backwards
            for year in range(current_year, 2019, -1):
                start_month = current_month if year == current_year else 12

                for month in range(start_month, 0, -1):
                    start_date = datetime(year, month, 1)
                    end_date = (
                        datetime(year, month + 1, 1)
                        if month < 12
                        else datetime(year + 1, 1, 1)
                    )

                    filter_expr = (
                        f"published_date >= {int(start_date.timestamp())} and "
                        f"published_date < {int(end_date.timestamp())}"
                    )

                    request_data = {
                        "collectionName": self.collection_name,
                        "filter": filter_expr,
                        "outputFields": ["published_date"],
                        "limit": 100,
                    }

                    response = await self._make_request("query", request_data)
                    data = response.get("data", [])

                    if data:
                        month_max = max(item.get("published_date", 0) for item in data)
                        max_timestamp = max(max_timestamp, month_max)

                        if year >= current_year - 1:
                            break

                if max_timestamp > 0 and year >= current_year - 1:
                    break

            if max_timestamp > 0:
                latest_date = datetime.fromtimestamp(max_timestamp)
                self.logger.info(
                    f"Latest date in database: {latest_date.strftime('%Y-%m-%d')}"
                )
                return latest_date

            self.logger.info("No data found in database")
            return None

        except Exception as e:
            self.logger.error(f"Failed to get latest date: {e}")
            return None

    async def _make_request(
        self, endpoint: str, data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Make HTTP request with retry logic."""
        url = self.endpoints[endpoint]
        headers = {
            "Accept": "application/json",
            "Authorization": f"Bearer {self.token}",
            "Content-Type": "application/json",
        }

        connector = aiohttp.TCPConnector(limit=10, limit_per_host=5)

        async with aiohttp.ClientSession(
            timeout=self.timeout, connector=connector
        ) as session:
            last_exception = None

            for attempt in range(self.max_retries):
                try:
                    async with session.post(
                        url, json=data, headers=headers
                    ) as response:
                        if response.status >= 500:
                            raise aiohttp.ClientError(
                                f"Server error: {response.status}"
                            )

                        response.raise_for_status()
                        result = await response.json()

                        # Check for API error codes
                        if isinstance(result, dict):
                            code = result.get("code")
                            if code is not None and code != 0:
                                raise ValueError(
                                    f"API error {code}: {result.get('message', '')}"
                                )

                        return result

                except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                    last_exception = e
                    if attempt + 1 < self.max_retries:
                        delay = self.retry_delays[
                            min(attempt, len(self.retry_delays) - 1)
                        ]
                        self.logger.warning(
                            f"Retry {attempt + 1}/{self.max_retries} after {delay}s: {e}"
                        )
                        await asyncio.sleep(delay)

            raise Exception(f"All {self.max_retries} retries failed: {last_exception}")
