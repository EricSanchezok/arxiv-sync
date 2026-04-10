"""
ArXiv Search API - FastAPI application.

This is the main entry point for the search API service.
It provides endpoints for searching papers in the arXiv database.
"""

from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from .api.schemas import (
    DeepHealthResponse,
    ErrorResponse,
    HealthResponse,
    SearchRequest,
    SearchResponse,
    SearchMode,
)
from .config import Config
from .logger import get_logger
from .search_service import ArxivSearchService

# Global service instance
_search_service: Optional[ArxivSearchService] = None
_config: Optional[Config] = None
_logger = get_logger("ArxivSearchAPI")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan - initialize and cleanup resources."""
    global _search_service, _config

    # Startup
    _logger.info("Starting ArXiv Search API...")
    _config = Config.from_env()

    # Validate configuration
    missing = _config.validate_api()
    if missing:
        _logger.error(f"Missing required configuration: {missing}")
        raise RuntimeError(f"Missing configuration: {', '.join(missing)}")

    # Initialize search service
    _search_service = ArxivSearchService(_config)
    _logger.info("ArXiv Search API started successfully")

    yield

    # Shutdown
    _logger.info("Shutting down ArXiv Search API...")
    if _search_service:
        await _search_service.close()
    _search_service = None
    _config = None
    _logger.info("ArXiv Search API stopped")


# Create FastAPI app
app = FastAPI(
    title="ArXiv Search API",
    description=(
        "API service for searching arXiv papers. "
        "Supports semantic search, metadata filtering, and reranking."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# Add CORS middleware for agent integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """
    Check lightweight API service health.

    This endpoint only verifies that the API process is initialized.
    """
    if not _search_service or not _config:
        raise HTTPException(status_code=503, detail="Service not initialized")

    health = await _search_service.check_health()

    return HealthResponse(
        status="healthy" if health["service_initialized"] else "degraded",
        version="1.0.0",
        service_initialized=health["service_initialized"],
    )


@app.get("/health/deep", response_model=DeepHealthResponse, tags=["Health"])
async def deep_health_check():
    """
    Check deep API health.

    This endpoint performs live dependency checks against database and model services.
    """
    if not _search_service or not _config:
        raise HTTPException(status_code=503, detail="Service not initialized")

    health = await _search_service.check_deep_health()
    all_healthy = all(health.values())

    return DeepHealthResponse(
        status="healthy" if all_healthy else "degraded",
        version="1.0.0",
        service_initialized=True,
        database_connected=health["database_connected"],
        embedding_available=health["embedding_available"],
        reranker_available=health["reranker_available"],
    )


@app.post(
    "/search",
    response_model=SearchResponse,
    responses={400: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
    tags=["Search"],
)
async def search_papers(request: SearchRequest):
    """
    Search for arXiv papers.

    Supports three search modes:
    - **semantic**: Vector similarity search using query text
    - **metadata**: Filter-only search (by author, category, date, title keywords)
    - **hybrid**: Combines vector search with metadata filters (default)

    Results can be reranked using a cross-encoder model for better relevance.

    ## Examples

    ### Semantic search for AI papers
    ```json
    {
        "query": "transformer attention mechanisms for language models",
        "categories": ["cs.AI", "cs.CL"],
        "top_k": 20
    }
    ```

    ### Find papers by specific author
    ```json
    {
        "authors": ["Yann LeCun"],
        "start_date": "2020-01-01",
        "mode": "metadata"
    }
    ```

    ### Comprehensive literature survey
    ```json
    {
        "query": "protein structure prediction using deep learning",
        "categories": ["q-bio.BM", "cs.LG"],
        "start_date": "2020-01-01",
        "end_date": "2024-12-31",
        "top_k": 50,
        "rerank": true
    }
    ```
    """
    if not _search_service:
        raise HTTPException(status_code=503, detail="Service not initialized")

    # Validate request
    if request.mode in (SearchMode.SEMANTIC, SearchMode.HYBRID) and not request.query:
        raise HTTPException(
            status_code=400,
            detail="Query is required for semantic/hybrid search mode",
        )

    if request.mode == SearchMode.METADATA and not any(
        [
            request.authors,
            request.categories,
            request.start_date,
            request.end_date,
            request.title_keywords,
        ]
    ):
        raise HTTPException(
            status_code=400,
            detail="At least one filter is required for metadata search mode",
        )

    try:
        response = await _search_service.search(request)
        return response
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        _logger.error(f"Search failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")


@app.get(
    "/search",
    response_model=SearchResponse,
    responses={400: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
    tags=["Search"],
)
async def search_papers_get(
    query: Optional[str] = Query(
        default=None,
        description="Natural language search query",
        max_length=2000,
    ),
    authors: Optional[str] = Query(
        default=None,
        description="Comma-separated author names",
    ),
    categories: Optional[str] = Query(
        default=None,
        description="Comma-separated arXiv categories (e.g., 'cs.AI,cs.LG')",
    ),
    start_date: Optional[str] = Query(
        default=None,
        description="Start date (YYYY-MM-DD)",
        pattern=r"^\d{4}-\d{2}-\d{2}$",
    ),
    end_date: Optional[str] = Query(
        default=None,
        description="End date (YYYY-MM-DD)",
        pattern=r"^\d{4}-\d{2}-\d{2}$",
    ),
    title_keywords: Optional[str] = Query(
        default=None,
        description="Comma-separated keywords to match in title",
    ),
    mode: SearchMode = Query(
        default=SearchMode.HYBRID,
        description="Search mode",
    ),
    top_k: int = Query(
        default=10,
        ge=1,
        le=100,
        description="Number of results",
    ),
    rerank: bool = Query(
        default=True,
        description="Whether to rerank results",
    ),
    include_summary: bool = Query(
        default=True,
        description="Include paper abstracts",
    ),
):
    """
    Search for arXiv papers (GET method).

    Alternative to POST for simple queries. Parameters are passed as query strings.
    """
    # Convert comma-separated strings to lists
    request = SearchRequest(
        query=query,
        authors=authors.split(",") if authors else None,
        categories=categories.split(",") if categories else None,
        start_date=start_date,
        end_date=end_date,
        title_keywords=title_keywords.split(",") if title_keywords else None,
        mode=mode,
        top_k=top_k,
        rerank=rerank,
        include_summary=include_summary,
    )

    return await search_papers(request)


def run_server():
    """Run the API server."""
    import uvicorn

    config = Config.from_env()
    uvicorn.run(
        "src.api_app:app",
        host=config.api_host,
        port=config.api_port,
        reload=False,
    )


if __name__ == "__main__":
    run_server()
