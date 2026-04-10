"""
API request/response schemas for arxiv search service.

Design rationale for search parameters:
- For comprehensive literature surveys, researchers need:
  1. Semantic search (query) - find papers by meaning/topic
  2. Metadata filters - narrow by author, category, date
  3. Result control - how many, how to rank
"""

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator


class SearchMode(str, Enum):
    """Search mode determines how query and filters are combined."""

    SEMANTIC = "semantic"  # Pure vector similarity search
    METADATA = "metadata"  # Filter-only search (no embedding needed)
    HYBRID = "hybrid"  # Vector search + metadata filters (default)


class SortOrder(str, Enum):
    """Sort order for results."""

    RELEVANCE = "relevance"  # By vector similarity / rerank score
    DATE_DESC = "date_desc"  # Newest first
    DATE_ASC = "date_asc"  # Oldest first


class SearchRequest(BaseModel):
    """
    ArXiv paper search request.

    A well-designed search for literature surveys should support:
    - Broad topic exploration via semantic query
    - Precise filtering by metadata
    - Flexible result control
    """

    # Semantic search
    query: Optional[str] = Field(
        default=None,
        description=(
            "Natural language search query. Used for semantic/vector similarity search. "
            "Examples: 'transformer attention mechanisms', 'protein folding deep learning', "
            "'reinforcement learning robotics manipulation'"
        ),
        max_length=2000,
    )

    # Author filter - supports partial matching
    authors: Optional[List[str]] = Field(
        default=None,
        description=(
            "Filter by author names. Papers matching ANY author in list are returned. "
            "Use full names for accuracy. For Chinese names, use Western order (e.g., 'San Zhang')."
        ),
        max_length=20,
    )

    # Category filter
    categories: Optional[List[str]] = Field(
        default=None,
        description=(
            "ArXiv categories to filter by (e.g., ['cs.AI', 'cs.LG', 'stat.ML']). "
            "Papers matching ANY category are returned."
        ),
        max_length=20,
    )

    # Date range filter
    start_date: Optional[str] = Field(
        default=None,
        description="Start date (inclusive) in YYYY-MM-DD format.",
        pattern=r"^\d{4}-\d{2}-\d{2}$",
    )
    end_date: Optional[str] = Field(
        default=None,
        description="End date (inclusive) in YYYY-MM-DD format.",
        pattern=r"^\d{4}-\d{2}-\d{2}$",
    )

    # Title/keyword filter (exact substring match)
    title_keywords: Optional[List[str]] = Field(
        default=None,
        description=(
            "Keywords that must appear in the paper title. "
            "ALL keywords must match (AND logic)."
        ),
        max_length=10,
    )

    # Search mode
    mode: SearchMode = Field(
        default=SearchMode.HYBRID,
        description=(
            "Search mode: 'semantic' (vector only), 'metadata' (filters only), "
            "'hybrid' (vector + filters, default)"
        ),
    )

    # Result control
    top_k: int = Field(
        default=10,
        ge=1,
        le=100,
        description="Number of papers to return (1-100).",
    )

    # Reranking
    rerank: bool = Field(
        default=True,
        description=(
            "Whether to rerank results using a cross-encoder model. "
            "Improves relevance but adds latency. Only applies when query is provided."
        ),
    )

    # Output control
    include_summary: bool = Field(
        default=True,
        description="Include paper abstracts in response.",
    )

    @field_validator("query")
    @classmethod
    def validate_query(cls, v):
        """Strip whitespace from query."""
        return v.strip() if v else None

    @field_validator("start_date", "end_date")
    @classmethod
    def validate_date(cls, v):
        """Validate date is a real date, not just pattern match."""
        if v is None:
            return v
        try:
            datetime.strptime(v, "%Y-%m-%d")
            return v
        except ValueError:
            raise ValueError(
                f"Invalid date '{v}'. Must be a valid date in YYYY-MM-DD format."
            )

    def requires_embedding(self) -> bool:
        """Check if this request needs embedding generation."""
        return self.mode in (SearchMode.SEMANTIC, SearchMode.HYBRID) and bool(
            self.query
        )


class PaperResult(BaseModel):
    """Single paper in search results."""

    id: str = Field(description="ArXiv paper ID (e.g., '2401.12345')")
    title: str = Field(description="Paper title")
    authors: List[str] = Field(description="List of author names")
    categories: List[str] = Field(description="ArXiv categories")
    published_date: Optional[str] = Field(
        default=None, description="Publication date in ISO format"
    )
    summary: Optional[str] = Field(
        default=None, description="Paper abstract (if include_summary=True)"
    )
    pdf_url: str = Field(description="URL to PDF")
    arxiv_url: str = Field(description="URL to arXiv abstract page")
    score: Optional[float] = Field(
        default=None, description="Relevance score (higher is better)"
    )

    @classmethod
    def from_paper(
        cls,
        paper: Dict[str, Any],
        include_summary: bool = True,
        score: Optional[float] = None,
    ) -> "PaperResult":
        """Create from database paper dict."""
        # Normalize Zilliz nested array format
        paper = cls._normalize_zilliz_data(paper)

        paper_id = paper.get("id", "")

        # Handle published_date - could be timestamp or datetime
        pub_date = paper.get("published_date")
        if isinstance(pub_date, (int, float)) and pub_date > 0:
            pub_date_str = datetime.fromtimestamp(pub_date).strftime("%Y-%m-%d")
        elif isinstance(pub_date, datetime):
            pub_date_str = pub_date.strftime("%Y-%m-%d")
        elif isinstance(pub_date, str):
            pub_date_str = pub_date
        else:
            pub_date_str = None

        return cls(
            id=paper_id,
            title=paper.get("title", ""),
            authors=paper.get("authors", []),
            categories=paper.get("categories", []),
            published_date=pub_date_str,
            summary=paper.get("summary") if include_summary else None,
            pdf_url=paper.get("pdf_url") or f"https://arxiv.org/pdf/{paper_id}",
            arxiv_url=f"https://arxiv.org/abs/{paper_id}",
            score=score,
        )

    @staticmethod
    def _normalize_zilliz_data(data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Normalize Zilliz nested array format to flat format.

        Zilliz returns: {"authors": {"Data": {"StringData": {"data": [...]}}}}
        We need: {"authors": [...]}
        """
        normalized = {}
        for key, value in data.items():
            if isinstance(value, dict) and "Data" in value:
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
        return normalized


class SearchResponse(BaseModel):
    """ArXiv search response."""

    papers: List[PaperResult] = Field(description="List of matching papers")
    total: int = Field(description="Number of papers returned")
    query: Optional[str] = Field(
        default=None, description="Original search query (if provided)"
    )
    mode: SearchMode = Field(description="Search mode used")
    reranked: bool = Field(default=False, description="Whether results were reranked")


class ErrorResponse(BaseModel):
    """Error response."""

    error: str = Field(description="Error message")
    detail: Optional[str] = Field(default=None, description="Detailed error info")


class HealthResponse(BaseModel):
    """Lightweight health check response."""

    status: str = Field(description="Service status")
    version: str = Field(description="API version")
    service_initialized: bool = Field(
        description="Whether the search service is initialized and ready to accept requests"
    )


class DeepHealthResponse(HealthResponse):
    """Deep health check response with dependency status."""

    database_connected: bool = Field(description="Database connectivity status")
    embedding_available: bool = Field(description="Embedding service status")
    reranker_available: bool = Field(description="Reranker service status")
