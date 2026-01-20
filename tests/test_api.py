"""
Tests for ArXiv Search API schemas and database filters.
"""

from datetime import datetime, timezone

import pytest

from src.api.schemas import (
    PaperResult,
    SearchMode,
    SearchRequest,
    SearchResponse,
)
from src.database import ZillizDatabase


class TestSearchRequest:
    """Test SearchRequest validation and methods."""

    def test_default_values(self):
        """Test default request values."""
        request = SearchRequest()
        assert request.query is None
        assert request.authors is None
        assert request.categories is None
        assert request.mode == SearchMode.HYBRID
        assert request.top_k == 10
        assert request.rerank is True
        assert request.include_summary is True

    def test_requires_embedding_semantic(self):
        """Test requires_embedding for semantic mode."""
        request = SearchRequest(query="test query", mode=SearchMode.SEMANTIC)
        assert request.requires_embedding() is True

    def test_requires_embedding_hybrid(self):
        """Test requires_embedding for hybrid mode."""
        request = SearchRequest(query="test query", mode=SearchMode.HYBRID)
        assert request.requires_embedding() is True

    def test_requires_embedding_metadata(self):
        """Test requires_embedding for metadata mode."""
        request = SearchRequest(mode=SearchMode.METADATA)
        assert request.requires_embedding() is False

    def test_requires_embedding_no_query(self):
        """Test requires_embedding without query."""
        request = SearchRequest(mode=SearchMode.SEMANTIC)
        assert request.requires_embedding() is False


class TestPaperResult:
    """Test PaperResult creation."""

    def test_from_paper_dict(self):
        """Test creating PaperResult from database dict."""
        paper_data = {
            "id": "2401.12345",
            "title": "Test Paper Title",
            "authors": ["Author One", "Author Two"],
            "categories": ["cs.AI", "cs.LG"],
            "summary": "This is a test summary.",
            "published_date": 1704067200,  # 2024-01-01 UTC
            "pdf_url": "https://arxiv.org/pdf/2401.12345",
        }

        result = PaperResult.from_paper(paper_data, include_summary=True, score=0.95)

        assert result.id == "2401.12345"
        assert result.title == "Test Paper Title"
        assert result.authors == ["Author One", "Author Two"]
        assert result.categories == ["cs.AI", "cs.LG"]
        assert result.summary == "This is a test summary."
        assert result.published_date == "2024-01-01"
        assert result.score == 0.95
        assert result.arxiv_url == "https://arxiv.org/abs/2401.12345"

    def test_from_paper_exclude_summary(self):
        """Test excluding summary from result."""
        paper_data = {
            "id": "2401.12345",
            "title": "Test Paper",
            "authors": [],
            "categories": [],
            "summary": "Should be excluded",
        }

        result = PaperResult.from_paper(paper_data, include_summary=False)
        assert result.summary is None


class TestSearchResponse:
    """Test SearchResponse."""

    def test_response_fields(self):
        """Test response creation."""
        response = SearchResponse(
            papers=[],
            total=0,
            query="test",
            mode=SearchMode.HYBRID,
            reranked=True,
        )
        assert response.papers == []
        assert response.total == 0
        assert response.query == "test"
        assert response.mode == SearchMode.HYBRID
        assert response.reranked is True


class TestDatabaseFilters:
    """Test ZillizDatabase filter building."""

    @pytest.fixture
    def database(self):
        """Create a database instance (no actual connection needed for filter tests)."""
        return ZillizDatabase(
            base_url="http://test",
            token="test_token",
        )

    def test_build_filter_empty(self, database):
        """Test building filter with no parameters."""
        filter_expr = database.build_filter_expr()
        assert filter_expr is None

    def test_build_filter_single_author(self, database):
        """Test filter with single author."""
        filter_expr = database.build_filter_expr(authors=["John Smith"])
        assert filter_expr == "(array_contains(authors, 'John Smith'))"

    def test_build_filter_multiple_authors(self, database):
        """Test filter with multiple authors (OR logic)."""
        filter_expr = database.build_filter_expr(authors=["John Smith", "Jane Doe"])
        assert "array_contains(authors, 'John Smith')" in filter_expr
        assert "array_contains(authors, 'Jane Doe')" in filter_expr
        assert " or " in filter_expr

    def test_build_filter_categories(self, database):
        """Test filter with categories."""
        filter_expr = database.build_filter_expr(categories=["cs.AI", "cs.LG"])
        assert "array_contains(categories, 'cs.AI')" in filter_expr
        assert "array_contains(categories, 'cs.LG')" in filter_expr

    def test_build_filter_date_range(self, database):
        """Test filter with date range."""
        filter_expr = database.build_filter_expr(
            start_date="2024-01-01",
            end_date="2024-12-31",
        )
        assert "published_date >=" in filter_expr
        assert "published_date <" in filter_expr

    def test_build_filter_title_keywords(self, database):
        """Test filter with title keywords (AND logic)."""
        filter_expr = database.build_filter_expr(
            title_keywords=["transformer", "attention"]
        )
        assert "title like '%transformer%'" in filter_expr
        assert "title like '%attention%'" in filter_expr
        assert " and " in filter_expr

    def test_build_filter_combined(self, database):
        """Test combined filters."""
        filter_expr = database.build_filter_expr(
            authors=["Author"],
            categories=["cs.AI"],
            start_date="2024-01-01",
        )
        assert "array_contains(authors, 'Author')" in filter_expr
        assert "array_contains(categories, 'cs.AI')" in filter_expr
        assert "published_date >=" in filter_expr
        # All conditions should be ANDed together
        assert " and " in filter_expr

    def test_build_filter_escapes_quotes(self, database):
        """Test that quotes in author names are escaped."""
        filter_expr = database.build_filter_expr(authors=["O'Connor"])
        assert "O''Connor" in filter_expr  # Single quote escaped


class TestSearchModes:
    """Test search mode enum."""

    def test_mode_values(self):
        """Test all mode values exist."""
        assert SearchMode.SEMANTIC.value == "semantic"
        assert SearchMode.METADATA.value == "metadata"
        assert SearchMode.HYBRID.value == "hybrid"
