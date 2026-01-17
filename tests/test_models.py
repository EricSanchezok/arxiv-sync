"""Tests for ArxivPaper model."""

from datetime import datetime

import pytest

from src.models import ArxivPaper


def test_arxiv_paper_creation():
    """Test basic ArxivPaper creation."""
    paper = ArxivPaper(
        id="2501.12345",
        title="Test Paper Title",
        authors=["Alice", "Bob"],
        categories=["cs.AI", "cs.LG"],
        summary="This is a test summary.",
    )

    assert paper.id == "2501.12345"
    assert paper.title == "Test Paper Title"
    assert paper.authors == ["Alice", "Bob"]
    assert paper.categories == ["cs.AI", "cs.LG"]
    assert paper.summary == "This is a test summary."


def test_arxiv_paper_defaults():
    """Test ArxivPaper default values."""
    paper = ArxivPaper(id="2501.00001")

    assert paper.title == ""
    assert paper.authors == []
    assert paper.categories == []
    assert paper.summary == ""
    assert paper.published_date is None
    assert paper.pdf_url == ""


def test_primary_category():
    """Test primary_category property."""
    paper = ArxivPaper(id="2501.12345", categories=["cs.AI", "cs.LG"])
    assert paper.primary_category == "cs.AI"

    paper_no_cat = ArxivPaper(id="2501.12345")
    assert paper_no_cat.primary_category is None


def test_year_property():
    """Test year property extraction."""
    paper = ArxivPaper(
        id="2501.12345",
        published_date=datetime(2025, 1, 15),
    )
    assert paper.year == 2025

    paper_no_date = ArxivPaper(id="2501.12345")
    assert paper_no_date.year is None


def test_embedding_text():
    """Test embedding_text property."""
    paper = ArxivPaper(
        id="2501.12345",
        title="Test Title",
        summary="Test Summary",
    )
    assert paper.embedding_text == "Test Title\n\nTest Summary"


def test_to_dict():
    """Test to_dict serialization."""
    paper = ArxivPaper(
        id="2501.12345",
        title="Test Paper",
        authors=["Alice"],
        categories=["cs.AI"],
        summary="Summary",
        published_date=datetime(2025, 1, 15, 12, 0, 0),
    )

    data = paper.to_dict()

    assert data["id"] == "2501.12345"
    assert data["title"] == "Test Paper"
    assert data["authors"] == ["Alice"]
    assert data["categories"] == ["cs.AI"]
    assert data["summary"] == "Summary"
    assert data["published_date"] == "2025-01-15T12:00:00"


def test_from_dict():
    """Test from_dict deserialization."""
    data = {
        "id": "2501.12345",
        "title": "Test Paper",
        "authors": ["Alice", "Bob"],
        "categories": ["cs.AI"],
        "summary": "A summary",
        "published_date": "2025-01-15T12:00:00",
        "pdf_url": "http://arxiv.org/pdf/2501.12345",
    }

    paper = ArxivPaper.from_dict(data)

    assert paper.id == "2501.12345"
    assert paper.title == "Test Paper"
    assert paper.authors == ["Alice", "Bob"]
    assert paper.published_date == datetime(2025, 1, 15, 12, 0, 0)


def test_from_dict_minimal():
    """Test from_dict with minimal data."""
    data = {"id": "2501.12345"}
    paper = ArxivPaper.from_dict(data)

    assert paper.id == "2501.12345"
    assert paper.title == ""
    assert paper.authors == []


def test_to_db_format():
    """Test to_db_format for database insertion."""
    paper = ArxivPaper(
        id="2501.12345",
        title="Test Paper",
        published_date=datetime(2025, 1, 15, 12, 0, 0),
    )
    embedding = [0.1] * 4096

    db_data = paper.to_db_format(embedding)

    assert db_data["id"] == "2501.12345"
    assert db_data["title"] == "Test Paper"
    assert db_data["embedding"] == embedding
    assert db_data["published_date"] == int(datetime(2025, 1, 15, 12, 0, 0).timestamp())


def test_str_repr():
    """Test string representations."""
    paper = ArxivPaper(
        id="2501.12345",
        title="A Very Long Title That Should Be Truncated In String Representation",
        authors=["Alice", "Bob"],
        categories=["cs.AI"],
    )

    str_repr = str(paper)
    assert "2501.12345" in str_repr
    assert "..." in str_repr

    repr_str = repr(paper)
    assert "2501.12345" in repr_str
    assert "authors=2" in repr_str
