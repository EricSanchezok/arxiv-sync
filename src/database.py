"""
Zilliz Database Client - Store and query papers in Zilliz Cloud
"""

import asyncio
from datetime import datetime, time, timedelta, timezone
from typing import Any, Dict, List, Optional, Set

import aiohttp

from .models import ArxivPaper
from .logger import get_logger


class ZillizDatabase:
    """Client for Zilliz Cloud vector database."""

    # All output fields for paper data
    OUTPUT_FIELDS = [
        "id",
        "title",
        "authors",
        "categories",
        "summary",
        "published_date",
        "submitted_date",
        "pdf_url",
        "doi",
    ]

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
            "search": f"{self.base_url}/v2/vectordb/entities/search",
        }

        # HTTP client configuration
        self.timeout = aiohttp.ClientTimeout(total=120, connect=10, sock_read=60)
        self.max_retries = 5
        self.retry_delays = [1, 2, 4, 8, 16]
        self._session: Optional[aiohttp.ClientSession] = None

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

    async def _get_session(self) -> aiohttp.ClientSession:
        """Get or create the shared aiohttp session."""
        if self._session is None or self._session.closed:
            connector = aiohttp.TCPConnector(limit=10, limit_per_host=5)
            self._session = aiohttp.ClientSession(
                timeout=self.timeout,
                connector=connector,
            )
        return self._session

    async def close(self) -> None:
        """Close the shared aiohttp session."""
        if self._session is not None and not self._session.closed:
            await self._session.close()
        self._session = None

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
        session = await self._get_session()
        last_exception = None

        for attempt in range(self.max_retries):
            try:
                async with session.post(url, json=data, headers=headers) as response:
                    if response.status >= 500:
                        raise aiohttp.ClientError(f"Server error: {response.status}")

                    response.raise_for_status()
                    result = await response.json()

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
                    delay = self.retry_delays[min(attempt, len(self.retry_delays) - 1)]
                    self.logger.warning(
                        f"Retry {attempt + 1}/{self.max_retries} after {delay}s: {e}"
                    )
                    await asyncio.sleep(delay)

        raise Exception(f"All {self.max_retries} retries failed: {last_exception}")

    async def hybrid_search(
        self,
        query_vector: List[float],
        limit: int = 10,
        filter_expr: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Perform vector similarity search with optional metadata filter.

        Args:
            query_vector: Embedding vector for similarity search
            limit: Maximum number of results
            filter_expr: Optional filter expression (e.g., "category == 'cs.AI'")

        Returns:
            Search results with paper data and scores
        """
        request_data = {
            "collectionName": self.collection_name,
            "data": [query_vector],
            "annsField": "embedding",
            "limit": limit,
            "outputFields": self.OUTPUT_FIELDS,
        }

        if filter_expr:
            request_data["filter"] = filter_expr

        try:
            response = await self._make_request("search", request_data)
            results = response.get("data", [])

            # Handle different Zilliz response formats
            # Could be: list of papers, nested list [[papers]], or single dict
            if isinstance(results, dict):
                # Single result returned as dict
                papers = [results]
            elif isinstance(results, list) and results:
                if isinstance(results[0], list):
                    # Nested list format: [[paper1, paper2, ...]]
                    papers = results[0]
                elif isinstance(results[0], dict):
                    # Flat list format: [paper1, paper2, ...]
                    papers = results
                else:
                    papers = []
            else:
                papers = []

            self.logger.debug(f"Hybrid search returned {len(papers)} results")
            return {"data": papers, "total": len(papers)}
        except Exception as e:
            self.logger.error(f"Hybrid search failed: {e}")
            raise

    async def metadata_search(
        self,
        filter_expr: str,
        limit: int = 10,
    ) -> Dict[str, Any]:
        """
        Search papers by metadata filters only (no vector search).

        Args:
            filter_expr: Filter expression (required)
            limit: Maximum number of results

        Returns:
            Query results with paper data
        """
        request_data = {
            "collectionName": self.collection_name,
            "filter": filter_expr,
            "outputFields": self.OUTPUT_FIELDS,
            "limit": limit,
        }

        try:
            response = await self._make_request("query", request_data)
            papers = response.get("data", [])
            self.logger.debug(f"Metadata search returned {len(papers)} results")
            return {"data": papers, "total": len(papers)}
        except Exception as e:
            self.logger.error(f"Metadata search failed: {e}")
            raise

    def build_filter_expr(
        self,
        authors: Optional[List[str]] = None,
        categories: Optional[List[str]] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        title_keywords: Optional[List[str]] = None,
    ) -> Optional[str]:
        """
        Build filter expression for Zilliz query.

        Args:
            authors: List of author names to filter by (OR logic)
            categories: List of categories to filter by (OR logic)
            start_date: Start date in YYYY-MM-DD format (inclusive)
            end_date: End date in YYYY-MM-DD format (inclusive)
            title_keywords: Keywords that must appear in title (AND logic)

        Returns:
            Filter expression string or None if no filters
        """
        filters = []

        # Author filter (any author matches)
        if authors:
            author_conditions = []
            for author in authors:
                escaped = author.replace("'", "''")
                author_conditions.append(f"array_contains(authors, '{escaped}')")
            if author_conditions:
                filters.append(f"({' or '.join(author_conditions)})")

        # Category filter (any category matches)
        if categories:
            cat_conditions = []
            for cat in categories:
                escaped = cat.replace("'", "''")
                cat_conditions.append(f"array_contains(categories, '{escaped}')")
            if cat_conditions:
                filters.append(f"({' or '.join(cat_conditions)})")

        # Date range filter (using UTC timestamps)
        if start_date:
            try:
                date_obj = datetime.strptime(start_date, "%Y-%m-%d").date()
                start_dt = datetime.combine(date_obj, time.min, tzinfo=timezone.utc)
                start_ts = int(start_dt.timestamp())
                filters.append(f"published_date >= {start_ts}")
            except ValueError:
                self.logger.warning(f"Invalid start_date format: {start_date}")

        if end_date:
            try:
                date_obj = datetime.strptime(end_date, "%Y-%m-%d").date()
                next_day = date_obj + timedelta(days=1)
                end_dt = datetime.combine(next_day, time.min, tzinfo=timezone.utc)
                end_ts = int(end_dt.timestamp())
                filters.append(f"published_date < {end_ts}")
            except ValueError:
                self.logger.warning(f"Invalid end_date format: {end_date}")

        # Title keyword filter (all keywords must match)
        if title_keywords:
            for keyword in title_keywords:
                escaped = keyword.replace("'", "''")
                filters.append(f"title like '%{escaped}%'")

        return " and ".join(filters) if filters else None

    def to_papers(self, search_results: Dict[str, Any]) -> List[ArxivPaper]:
        """
        Convert search results to ArxivPaper objects.

        Args:
            search_results: Results from hybrid_search or metadata_search

        Returns:
            List of ArxivPaper objects
        """
        papers = []
        for item in search_results.get("data", []):
            try:
                # Normalize the item (handle Zilliz nested array format)
                normalized = self._normalize_paper_data(item)

                paper = ArxivPaper.from_dict(normalized)
                papers.append(paper)
            except Exception as e:
                self.logger.warning(f"Failed to convert paper data: {e}")
                continue

        return papers

    def _normalize_paper_data(self, item: Dict[str, Any]) -> Dict[str, Any]:
        """
        Normalize paper data from Zilliz response format.

        Zilliz returns array fields in a nested structure:
        {"authors": {"Data": {"StringData": {"data": ["Author1", "Author2"]}}}}

        This function flattens it to:
        {"authors": ["Author1", "Author2"]}
        """
        normalized = {}

        for key, value in item.items():
            if isinstance(value, dict) and "Data" in value:
                # Handle nested Zilliz array format
                data_wrapper = value.get("Data", {})
                if "StringData" in data_wrapper:
                    normalized[key] = data_wrapper["StringData"].get("data", [])
                elif "LongData" in data_wrapper:
                    normalized[key] = data_wrapper["LongData"].get("data", [])
                elif "FloatData" in data_wrapper:
                    normalized[key] = data_wrapper["FloatData"].get("data", [])
                else:
                    normalized[key] = value
            else:
                normalized[key] = value

        # Handle published_date conversion from timestamp
        pub_ts = normalized.get("published_date")
        if isinstance(pub_ts, (int, float)) and pub_ts > 0:
            normalized["published_date"] = datetime.fromtimestamp(
                pub_ts, tz=timezone.utc
            )
        else:
            normalized["published_date"] = None

        # Handle submitted_date conversion
        sub_ts = normalized.get("submitted_date")
        if isinstance(sub_ts, (int, float)) and sub_ts > 0:
            normalized["submitted_date"] = datetime.fromtimestamp(
                sub_ts, tz=timezone.utc
            )
        else:
            normalized["submitted_date"] = None

        return normalized
