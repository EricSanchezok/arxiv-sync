"""
ArXiv Search Client - Lightweight client for agents to use the search API.

This client is designed to be used by agent tools. It wraps the API calls
and provides a simple interface for searching papers.

Usage:
    from src.api.client import ArxivSearchClient

    client = ArxivSearchClient(base_url="http://localhost:8000")

    # Semantic search
    results = await client.search(query="transformer attention mechanisms")

    # Filtered search
    results = await client.search(
        query="deep learning",
        categories=["cs.AI", "cs.LG"],
        start_date="2023-01-01",
        top_k=20
    )
"""

from typing import Any, Dict, List, Optional

import httpx

from .schemas import SearchMode, SearchRequest, SearchResponse


class ArxivSearchClient:
    """
    Client for ArXiv Search API.

    This is the interface that agent tools should use to search papers.
    No API keys needed - the service handles all authentication internally.
    """

    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        timeout: float = 60.0,
    ):
        """
        Initialize the client.

        Args:
            base_url: URL of the arxiv search API service
            timeout: Request timeout in seconds
        """
        self.base_url = base_url.rstrip("/")
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=httpx.Timeout(timeout),
        )

    async def search(
        self,
        query: Optional[str] = None,
        authors: Optional[List[str]] = None,
        categories: Optional[List[str]] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        title_keywords: Optional[List[str]] = None,
        mode: str = "hybrid",
        top_k: int = 10,
        rerank: bool = True,
        include_summary: bool = True,
    ) -> SearchResponse:
        """
        Search for arXiv papers.

        Args:
            query: Natural language search query (required for semantic/hybrid mode)
            authors: Filter by author names (OR logic)
            categories: Filter by arXiv categories (OR logic)
            start_date: Start date in YYYY-MM-DD format (inclusive)
            end_date: End date in YYYY-MM-DD format (inclusive)
            title_keywords: Keywords that must appear in title (AND logic)
            mode: Search mode - "semantic", "metadata", or "hybrid" (default)
            top_k: Number of results to return (1-100)
            rerank: Whether to rerank results using cross-encoder
            include_summary: Whether to include paper abstracts

        Returns:
            SearchResponse with list of papers

        Example:
            >>> results = await client.search(
            ...     query="protein folding deep learning",
            ...     categories=["q-bio.BM", "cs.LG"],
            ...     start_date="2020-01-01",
            ...     top_k=30,
            ...     rerank=True
            ... )
            >>> for paper in results.papers:
            ...     print(f"{paper.id}: {paper.title}")
        """
        request = SearchRequest(
            query=query,
            authors=authors,
            categories=categories,
            start_date=start_date,
            end_date=end_date,
            title_keywords=title_keywords,
            mode=SearchMode(mode),
            top_k=top_k,
            rerank=rerank,
            include_summary=include_summary,
        )

        response = await self._client.post(
            "/search",
            json=request.model_dump(exclude_none=True),
        )
        response.raise_for_status()

        return SearchResponse(**response.json())

    async def search_by_topic(
        self,
        topic: str,
        categories: Optional[List[str]] = None,
        years: int = 5,
        top_k: int = 30,
    ) -> SearchResponse:
        """
        Convenience method for topic-based literature survey.

        Args:
            topic: Research topic to search for
            categories: Optional category filters
            years: How many years back to search (default: 5)
            top_k: Number of papers to return

        Returns:
            SearchResponse with papers
        """
        from datetime import datetime, timedelta

        end_date = datetime.now().strftime("%Y-%m-%d")
        start_date = (datetime.now() - timedelta(days=365 * years)).strftime("%Y-%m-%d")

        return await self.search(
            query=topic,
            categories=categories,
            start_date=start_date,
            end_date=end_date,
            top_k=top_k,
            rerank=True,
        )

    async def search_by_author(
        self,
        author: str,
        start_date: Optional[str] = None,
        top_k: int = 20,
    ) -> SearchResponse:
        """
        Find papers by a specific author.

        Args:
            author: Author name
            start_date: Optional start date filter
            top_k: Number of papers to return

        Returns:
            SearchResponse with papers
        """
        return await self.search(
            authors=[author],
            start_date=start_date,
            mode="metadata",
            top_k=top_k,
            include_summary=True,
        )

    async def search_recent(
        self,
        categories: List[str],
        days: int = 7,
        top_k: int = 50,
    ) -> SearchResponse:
        """
        Find recent papers in specific categories.

        Args:
            categories: arXiv categories to search
            days: How many days back to search
            top_k: Number of papers to return

        Returns:
            SearchResponse with papers
        """
        from datetime import datetime, timedelta

        end_date = datetime.now().strftime("%Y-%m-%d")
        start_date = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")

        return await self.search(
            categories=categories,
            start_date=start_date,
            end_date=end_date,
            mode="metadata",
            top_k=top_k,
        )

    async def health_check(self) -> Dict[str, Any]:
        """Check if the API service is healthy."""
        response = await self._client.get("/health")
        response.raise_for_status()
        return response.json()

    async def close(self):
        """Close the HTTP client."""
        await self._client.aclose()

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()


def format_results_as_markdown(response: SearchResponse) -> str:
    """
    Format search results as Markdown for agent output.

    Args:
        response: SearchResponse from search

    Returns:
        Formatted Markdown string
    """
    parts = [f"**ArXiv Search Results ({response.total} papers):**"]

    if response.query:
        parts.append(f"*Query: {response.query}*")

    parts.append("")  # Empty line

    for i, paper in enumerate(response.papers, 1):
        pub_date = paper.published_date or "N/A"
        authors = ", ".join(paper.authors[:3])
        if len(paper.authors) > 3:
            authors += ", et al."

        parts.append(
            f"{i}. **{paper.title}**\n"
            f"   - **ID:** {paper.id}\n"
            f"   - **Authors:** {authors}\n"
            f"   - **Categories:** {', '.join(paper.categories)}\n"
            f"   - **Published:** {pub_date}\n"
        )

        if paper.summary:
            # Truncate summary for display
            summary = paper.summary.replace("\n", " ").strip()
            if len(summary) > 300:
                summary = summary[:300] + "..."
            parts.append(f"   - **Summary:** {summary}\n")

        parts.append(f"   - **Link:** {paper.arxiv_url}")

    return "\n".join(parts)
