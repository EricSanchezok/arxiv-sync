"""
ArXiv Search Service - Orchestrates search operations.

This service handles:
1. Query embedding generation (via SiliconFlow)
2. Vector/hybrid/metadata search
3. Result reranking (via SiliconFlow)
4. Response formatting
"""

from typing import Any, Dict, List, Optional, Tuple

from .api.schemas import (
    PaperResult,
    SearchMode,
    SearchRequest,
    SearchResponse,
)
from .config import Config
from .database import ZillizDatabase
from .logger import get_logger
from . import siliconflow


class ArxivSearchService:
    """
    Unified service for arxiv paper search.

    Uses SiliconFlow for embedding generation and reranking.
    """

    def __init__(self, config: Config):
        self.logger = get_logger("ArxivSearchService")
        self.config = config

        # Initialize database client
        self.database = ZillizDatabase(
            base_url=config.zilliz_base_url,
            token=config.zilliz_token,
            collection_name=config.collection_name,
        )

        # Store model names for SiliconFlow
        self.embedding_model = config.embedding_model
        self.reranker_model = config.reranker_model

        self.logger.info(
            f"ArxivSearchService initialized with embedding={self.embedding_model}, "
            f"reranker={self.reranker_model}"
        )

    async def search(self, request: SearchRequest) -> SearchResponse:
        """
        Execute search based on request parameters.

        Args:
            request: SearchRequest with query, filters, and options

        Returns:
            SearchResponse with papers and metadata
        """
        self.logger.info(
            f"Search request: mode={request.mode}, "
            f"query={request.query[:50] if request.query else None}..."
        )

        # Build filter expression
        filter_expr = self.database.build_filter_expr(
            authors=request.authors,
            categories=request.categories,
            start_date=request.start_date,
            end_date=request.end_date,
            title_keywords=request.title_keywords,
        )

        # Determine actual search mode
        actual_mode = request.mode
        if actual_mode == SearchMode.SEMANTIC and not request.query:
            actual_mode = SearchMode.METADATA
        if actual_mode == SearchMode.HYBRID and not request.query:
            actual_mode = SearchMode.METADATA

        # Execute search based on mode
        if actual_mode == SearchMode.METADATA:
            results = await self._metadata_search(filter_expr, request.top_k)
            reranked = False
        else:
            # Need embedding for semantic/hybrid search
            query_text = request.query or ""
            embedding = await siliconflow.get_embedding(
                text=query_text,
                model=self.embedding_model,
            )
            if embedding is None:
                raise ValueError("Failed to generate embedding for query")

            # Fetch more results for reranking
            search_limit = request.top_k * 3 if request.rerank else request.top_k
            results = await self._vector_search(
                embedding=embedding,
                filter_expr=filter_expr if actual_mode == SearchMode.HYBRID else None,
                limit=search_limit,
            )

            # Rerank if enabled and requested
            reranked = False
            if request.rerank and results:
                results, reranked = await self._rerank_results(
                    query=query_text,
                    results=results,
                    top_k=request.top_k,
                )
            else:
                # Limit results if not reranking
                results = results[: request.top_k]

        # Convert to response format
        papers = [
            PaperResult.from_paper(
                paper=item,
                include_summary=request.include_summary,
                score=item.get("distance") or item.get("score"),
            )
            for item in results
        ]

        return SearchResponse(
            papers=papers,
            total=len(papers),
            query=request.query,
            mode=actual_mode,
            reranked=reranked,
        )

    async def _vector_search(
        self,
        embedding: List[float],
        filter_expr: Optional[str],
        limit: int,
    ) -> List[Dict[str, Any]]:
        """Execute vector similarity search."""
        response = await self.database.hybrid_search(
            query_vector=embedding,
            limit=limit,
            filter_expr=filter_expr,
        )
        return response.get("data", [])

    async def _metadata_search(
        self,
        filter_expr: Optional[str],
        limit: int,
    ) -> List[Dict[str, Any]]:
        """Execute metadata-only search."""
        # If no filter, we can't do metadata search
        if not filter_expr:
            filter_expr = "id != ''"  # Match all

        response = await self.database.metadata_search(
            filter_expr=filter_expr,
            limit=limit,
        )
        return response.get("data", [])

    async def _rerank_results(
        self,
        query: str,
        results: List[Dict[str, Any]],
        top_k: int,
    ) -> Tuple[List[Dict[str, Any]], bool]:
        """
        Rerank search results using SiliconFlow cross-encoder.

        Returns:
            Tuple of (reranked results, success flag)
        """
        if not results:
            return results[:top_k], False

        # Build documents for reranking (title + summary)
        documents = []
        for paper in results:
            title = paper.get("title", "")
            summary = paper.get("summary", "")
            doc = f"{title}\n{summary}" if summary else title
            documents.append(doc)

        # Rerank using SiliconFlow
        try:
            rerank_results = await siliconflow.rerank(
                query=query,
                documents=documents,
                model=self.reranker_model,
                top_n=top_k,
            )

            if rerank_results:
                # Reorder results by rerank scores
                reranked = []
                for item in rerank_results:
                    idx = item.get("index", 0)
                    if 0 <= idx < len(results):
                        paper = results[idx].copy()
                        paper["score"] = item.get("score") or item.get(
                            "relevance_score"
                        )
                        reranked.append(paper)

                self.logger.debug(f"Reranked {len(reranked)} results")
                return reranked, True

        except Exception as e:
            self.logger.warning(f"Reranking failed, using original order: {e}")

        return results[:top_k], False

    async def check_health(self) -> Dict[str, bool]:
        """
        Check lightweight service health.

        Returns:
            Dict with process-level readiness only
        """
        return {"service_initialized": True}

    async def check_deep_health(self) -> Dict[str, bool]:
        """
        Check dependency health with live functionality probes.

        Returns:
            Dict with component status
        """
        health = {
            "database_connected": False,
            "embedding_available": False,
            "reranker_available": False,
        }

        try:
            await self.database.metadata_search("id != ''", limit=1)
            health["database_connected"] = True
        except Exception as e:
            self.logger.warning(f"Database health check failed: {e}")

        try:
            embedding = await siliconflow.get_embedding(
                text="test",
                model=self.embedding_model,
            )
            health["embedding_available"] = embedding is not None
        except Exception as e:
            self.logger.warning(f"Embedding health check failed: {e}")

        try:
            result = await siliconflow.rerank(
                query="test",
                documents=["test doc"],
                model=self.reranker_model,
            )
            health["reranker_available"] = result is not None
        except Exception as e:
            self.logger.warning(f"Reranker health check failed: {e}")

        return health

    async def close(self) -> None:
        """Close search service resources."""
        await self.database.close()
        self.logger.info("ArxivSearchService shutdown complete")
