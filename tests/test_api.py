"""
Tests for ArXiv Search API schemas and database filters.
"""

from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

from src.api.schemas import (
    DeepHealthResponse,
    HealthResponse,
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


class TestHealthSchemas:
    """Test health response schemas."""

    def test_lightweight_health_response_fields(self):
        """Test lightweight health response creation."""
        response = HealthResponse(
            status="healthy",
            version="1.0.0",
            service_initialized=True,
        )
        assert response.status == "healthy"
        assert response.version == "1.0.0"
        assert response.service_initialized is True

    def test_deep_health_response_fields(self):
        """Test deep health response creation."""
        response = DeepHealthResponse(
            status="degraded",
            version="1.0.0",
            service_initialized=True,
            database_connected=True,
            embedding_available=False,
            reranker_available=True,
        )
        assert response.status == "degraded"
        assert response.service_initialized is True
        assert response.database_connected is True
        assert response.embedding_available is False
        assert response.reranker_available is True


class TestApiHealthEndpoints:
    """Test API health endpoints and lifespan cleanup."""

    def test_lightweight_health_endpoint_uses_light_check(self, monkeypatch):
        """Test `/health` only uses the lightweight service check."""
        from src import api_app

        class StubConfig:
            def validate_api(self):
                return []

        class StubSearchService:
            instances = []

            def __init__(self, config):
                self.light_calls = 0
                self.deep_calls = 0
                self.closed = False
                StubSearchService.instances.append(self)

            async def check_health(self):
                self.light_calls += 1
                return {"service_initialized": True}

            async def check_deep_health(self):
                self.deep_calls += 1
                return {
                    "database_connected": True,
                    "embedding_available": True,
                    "reranker_available": True,
                }

            async def close(self):
                self.closed = True

        monkeypatch.setattr(api_app.Config, "from_env", lambda: StubConfig())
        monkeypatch.setattr(api_app, "ArxivSearchService", StubSearchService)

        with TestClient(api_app.app) as client:
            response = client.get("/health")
            assert response.status_code == 200
            assert response.json() == {
                "status": "healthy",
                "version": "1.0.0",
                "service_initialized": True,
            }
            service = StubSearchService.instances[-1]
            assert service.light_calls == 1
            assert service.deep_calls == 0

        assert StubSearchService.instances[-1].closed is True

    def test_deep_health_endpoint_runs_dependency_checks(self, monkeypatch):
        """Test `/health/deep` uses the deep service check."""
        from src import api_app

        class StubConfig:
            def validate_api(self):
                return []

        class StubSearchService:
            instances = []

            def __init__(self, config):
                self.light_calls = 0
                self.deep_calls = 0
                self.closed = False
                StubSearchService.instances.append(self)

            async def check_health(self):
                self.light_calls += 1
                return {"service_initialized": True}

            async def check_deep_health(self):
                self.deep_calls += 1
                return {
                    "database_connected": True,
                    "embedding_available": False,
                    "reranker_available": True,
                }

            async def close(self):
                self.closed = True

        monkeypatch.setattr(api_app.Config, "from_env", lambda: StubConfig())
        monkeypatch.setattr(api_app, "ArxivSearchService", StubSearchService)

        with TestClient(api_app.app) as client:
            response = client.get("/health/deep")
            assert response.status_code == 200
            assert response.json() == {
                "status": "degraded",
                "version": "1.0.0",
                "service_initialized": True,
                "database_connected": True,
                "embedding_available": False,
                "reranker_available": True,
            }
            service = StubSearchService.instances[-1]
            assert service.light_calls == 0
            assert service.deep_calls == 1

        assert StubSearchService.instances[-1].closed is True
