"""
Embedding Client - Generate embeddings via HTTP API
"""

import asyncio
from typing import List, Optional

import httpx

from .logger import get_logger


class EmbeddingClient:
    """Client for generating embeddings via HTTP API."""

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model_name: str,
        expected_dimension: int = 4096,
    ):
        self.logger = get_logger("EmbeddingClient")
        self.model_name = model_name
        self.expected_dimension = expected_dimension

        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            timeout=httpx.Timeout(60.0),
        )
        self.logger.info(f"EmbeddingClient initialized: {base_url}")

    async def get_embedding(self, text: str) -> Optional[List[float]]:
        """
        Generate embedding for a single text.

        Args:
            text: Text to embed

        Returns:
            Embedding vector or None if failed
        """
        try:
            response = await self._request_with_retry(text)

            if response and "data" in response and len(response["data"]) > 0:
                embedding = response["data"][0]["embedding"]
                if len(embedding) == self.expected_dimension:
                    return embedding
                else:
                    self.logger.warning(
                        f"Invalid embedding dimension: {len(embedding)}"
                    )
                    return None
            return None

        except Exception as e:
            self.logger.error(f"Failed to get embedding: {e}")
            return None

    async def _request_with_retry(
        self, text: str, max_retries: int = 3
    ) -> Optional[dict]:
        """Make embedding request with retry logic."""
        payload = {"model": self.model_name, "input": text}

        for attempt in range(max_retries):
            try:
                response = await self._client.post("/v1/embeddings", json=payload)
                response.raise_for_status()
                return response.json()
            except Exception as e:
                if attempt + 1 == max_retries:
                    raise
                delay = 5 * (2**attempt)  # Exponential backoff
                self.logger.warning(
                    f"Retry {attempt + 1}/{max_retries} after {delay}s: {e}"
                )
                await asyncio.sleep(delay)

        return None

    async def close(self):
        """Close the HTTP client."""
        await self._client.aclose()
