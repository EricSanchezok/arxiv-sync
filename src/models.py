"""
ArxivPaper - Data model for arXiv papers
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional


@dataclass
class ArxivPaper:
    """A clean, structured representation of an arXiv paper."""

    id: str  # arXiv ID without version (e.g., "2507.18009")
    title: str = ""
    authors: List[str] = field(default_factory=list)
    categories: List[str] = field(default_factory=list)
    summary: str = ""
    published_date: Optional[datetime] = None
    submitted_date: Optional[datetime] = None
    pdf_url: str = ""
    doi: Optional[str] = None

    @property
    def year(self) -> Optional[int]:
        """Extract year from published or submitted date."""
        if self.published_date:
            return self.published_date.year
        if self.submitted_date:
            return self.submitted_date.year
        return None

    @property
    def primary_category(self) -> Optional[str]:
        """Get the primary arXiv category."""
        return self.categories[0] if self.categories else None

    @property
    def embedding_text(self) -> str:
        """Text to use for embedding generation."""
        return f"{self.title}\n\n{self.summary}"

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation."""
        return {
            "id": self.id,
            "title": self.title,
            "authors": self.authors,
            "categories": self.categories,
            "summary": self.summary,
            "published_date": self.published_date.isoformat()
            if self.published_date
            else None,
            "submitted_date": self.submitted_date.isoformat()
            if self.submitted_date
            else None,
            "pdf_url": self.pdf_url,
            "doi": self.doi,
        }

    def to_db_format(self, embedding: List[float]) -> Dict[str, Any]:
        """Convert to database format with embedding."""
        published_timestamp = (
            int(self.published_date.timestamp()) if self.published_date else 0
        )
        submitted_timestamp = (
            int(self.submitted_date.timestamp()) if self.submitted_date else 0
        )

        return {
            "id": self.id,
            "embedding": embedding,
            "title": self.title,
            "authors": self.authors,
            "categories": self.categories,
            "summary": self.summary,
            "published_date": published_timestamp,
            "submitted_date": submitted_timestamp,
            "pdf_url": self.pdf_url,
            "doi": self.doi or "",
        }

    @classmethod
    def from_arxiv_result(cls, result) -> "ArxivPaper":
        """Create ArxivPaper from arxiv.Result object."""
        # Extract arXiv ID without version
        full_id = result.entry_id.split("/")[-1]
        base_id = full_id.split("v")[0] if "v" in full_id else full_id

        # Extract authors
        authors = [author.name for author in result.authors] if result.authors else []

        # Extract categories
        categories = list(result.categories) if result.categories else []

        # Generate PDF URL without version
        pdf_url = getattr(result, "pdf_url", "") or f"http://arxiv.org/pdf/{base_id}"
        if "/pdf/" in pdf_url:
            url_parts = pdf_url.split("/pdf/")
            if len(url_parts) == 2:
                url_id = url_parts[1].replace(".pdf", "")
                url_base_id = url_id.split("v")[0] if "v" in url_id else url_id
                pdf_url = f"{url_parts[0]}/pdf/{url_base_id}"

        return cls(
            id=base_id,
            title=(result.title or "").strip(),
            authors=authors,
            categories=categories,
            summary=result.summary or "",
            published_date=result.published,
            submitted_date=getattr(result, "updated", None),
            pdf_url=pdf_url,
            doi=result.doi,
        )

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ArxivPaper":
        """Create ArxivPaper from dictionary."""
        published_date = None
        if data.get("published_date"):
            if isinstance(data["published_date"], str):
                published_date = datetime.fromisoformat(data["published_date"])
            elif isinstance(data["published_date"], datetime):
                published_date = data["published_date"]

        submitted_date = None
        if data.get("submitted_date"):
            if isinstance(data["submitted_date"], str):
                submitted_date = datetime.fromisoformat(data["submitted_date"])
            elif isinstance(data["submitted_date"], datetime):
                submitted_date = data["submitted_date"]

        return cls(
            id=data["id"],
            title=data.get("title", ""),
            authors=data.get("authors", []),
            categories=data.get("categories", []),
            summary=data.get("summary", ""),
            published_date=published_date,
            submitted_date=submitted_date,
            pdf_url=data.get("pdf_url", ""),
            doi=data.get("doi"),
        )

    def __str__(self) -> str:
        return f"ArxivPaper(id='{self.id}', title='{self.title[:50]}...')"

    def __repr__(self) -> str:
        return f"ArxivPaper(id='{self.id}', authors={len(self.authors)}, categories={self.categories})"
