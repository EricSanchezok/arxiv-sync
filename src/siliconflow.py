"""
SiliconFlow API utilities for embeddings and reranking.

This module provides functions to interact with SiliconFlow API for:
- Embeddings: Get embeddings for text inputs with concurrent batch processing
- Reranking: Rerank documents based on query relevance
"""

import asyncio
import os
from typing import Any, Dict, List, Optional, Union

import httpx
from dotenv import load_dotenv

from .logger import get_logger

load_dotenv()

logger = get_logger("SiliconFlow")

# SiliconFlow API Configuration
SILICON_FLOW_API_KEY = os.getenv("SILICON_FLOW_API_KEY")
SILICON_FLOW_EMBEDDING_MAX_CONCURRENCY = int(
    os.getenv("SILICON_FLOW_EMBEDDING_MAX_CONCURRENCY", "8")
)

# Default model names
DEFAULT_EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-8B"
DEFAULT_RERANKER_MODEL = "Qwen/Qwen3-Reranker-8B"

# Model name normalization mapping for SiliconFlow API
MODEL_NAME_MAPPING = {
    "qwen3-embedding-8b": "Qwen/Qwen3-Embedding-8B",
    "qwen3_embedding_8b": "Qwen/Qwen3-Embedding-8B",
    "qwen3-embedding-8B": "Qwen/Qwen3-Embedding-8B",
    "qwen3-reranker-8b": "Qwen/Qwen3-Reranker-8B",
    "qwen3_reranker_8b": "Qwen/Qwen3-Reranker-8B",
    "qwen3-reranker-8B": "Qwen/Qwen3-Reranker-8B",
}


def normalize_model_name(model: str) -> str:
    """Normalize model name to SiliconFlow API format."""
    if not model:
        return model

    # Check if model name is in the mapping
    normalized = MODEL_NAME_MAPPING.get(model.lower())
    if normalized:
        return normalized

    # If model already contains '/', assume it's in correct format
    if "/" in model:
        return model

    # Otherwise, try to infer the correct format
    model_lower = model.lower()
    if "embedding" in model_lower:
        return DEFAULT_EMBEDDING_MODEL
    elif "reranker" in model_lower or "rerank" in model_lower:
        return DEFAULT_RERANKER_MODEL

    # Return as-is if we can't determine
    return model


async def _retry_on_exception(
    func,
    max_retries: int = 3,
    delay: int = 2,
    backoff: int = 2,
    *args,
    **kwargs,
):
    """Retry function execution with exponential backoff."""
    retries = 0
    current_delay = delay

    while True:
        try:
            return await func(*args, **kwargs)
        except (httpx.HTTPError, httpx.TimeoutException, httpx.ConnectError) as e:
            retries += 1
            logger.warning(f"Attempt {retries} failed: {type(e).__name__}: {e}")

            if retries > max_retries:
                logger.error(
                    f"Failed after {max_retries} retries, final error: {type(e).__name__}: {e}"
                )
                raise e

            logger.info(
                f"Retrying in {current_delay} seconds (attempt {retries + 1})..."
            )
            await asyncio.sleep(current_delay)
            current_delay += backoff


async def _get_single_embedding(
    client: httpx.AsyncClient,
    model: str,
    text: str,
    api_key: str,
) -> Optional[List[float]]:
    """Get embedding for a single text."""
    if not text or not isinstance(text, str) or not text.strip():
        logger.error(f"Invalid text input: {repr(text)}")
        return None

    url = "https://api.siliconflow.cn/v1/embeddings"
    payload = {"model": model, "input": text}
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    async def api_call():
        try:
            response = await client.post(url, json=payload, headers=headers)
            response.raise_for_status()
            return response.json()
        except httpx.HTTPStatusError as e:
            error_detail = {
                "status_code": e.response.status_code,
                "url": str(e.request.url),
            }
            try:
                error_detail["response_body"] = e.response.json()
            except Exception:
                error_detail["response_text"] = e.response.text[:500]
            logger.error(f"HTTP error details: {error_detail}")
            raise

    try:
        result = await _retry_on_exception(api_call, max_retries=3, delay=2, backoff=2)

        if "data" in result and len(result["data"]) > 0:
            embedding = result["data"][0].get("embedding")
            if embedding:
                return embedding

        logger.error(f"Invalid response format from SiliconFlow API: {result}")
        return None

    except Exception as e:
        logger.error(f"Failed to get embedding after all retries: {e}")
        return None


async def get_embedding(
    text: str,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
) -> Optional[List[float]]:
    """
    Get embedding for a single text.

    Args:
        text: Input text
        model: Model name (default: Qwen/Qwen3-Embedding-8B)
        api_key: API key (default: from SILICON_FLOW_API_KEY env)

    Returns:
        Embedding vector or None if failed
    """
    model = normalize_model_name(model or DEFAULT_EMBEDDING_MODEL)
    api_key = api_key or SILICON_FLOW_API_KEY

    if not api_key:
        logger.error("SILICON_FLOW_API_KEY not set")
        raise ValueError(
            "API key is required. Set SILICON_FLOW_API_KEY environment variable."
        )

    async with httpx.AsyncClient(
        timeout=httpx.Timeout(60.0), trust_env=False
    ) as client:
        return await _get_single_embedding(client, model, text, api_key)


async def get_embeddings(
    input_texts: Union[str, List[str]],
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    max_concurrency: Optional[int] = None,
) -> Optional[Union[List[float], List[List[float]]]]:
    """
    Get embeddings for multiple texts with concurrent batch processing.

    Args:
        input_texts: Single text or list of texts
        model: Model name (default: Qwen/Qwen3-Embedding-8B)
        api_key: API key (default: from SILICON_FLOW_API_KEY env)
        max_concurrency: Maximum concurrent requests

    Returns:
        Single embedding for single input, list of embeddings for multiple inputs
    """
    model = normalize_model_name(model or DEFAULT_EMBEDDING_MODEL)
    api_key = api_key or SILICON_FLOW_API_KEY

    if not api_key:
        logger.error("SILICON_FLOW_API_KEY not set")
        raise ValueError(
            "API key is required. Set SILICON_FLOW_API_KEY environment variable."
        )

    if max_concurrency is None:
        max_concurrency = SILICON_FLOW_EMBEDDING_MAX_CONCURRENCY

    # Handle single text input
    is_single = isinstance(input_texts, str)
    if is_single:
        input_texts = [input_texts]

    if not input_texts:
        logger.warning("Empty input texts list")
        return None if is_single else []

    # Filter out empty or invalid texts
    valid_inputs = []
    valid_indices = []
    for i, text in enumerate(input_texts):
        if text and isinstance(text, str) and text.strip():
            valid_inputs.append(text)
            valid_indices.append(i)
        else:
            logger.warning(f"Skipping invalid text at index {i}: {repr(text)}")

    if not valid_inputs:
        logger.error("No valid text inputs after filtering")
        return None if is_single else []

    logger.info(
        f"Getting embeddings for {len(valid_inputs)} text(s) using model {model}"
    )

    async with httpx.AsyncClient(
        timeout=httpx.Timeout(60.0), trust_env=False
    ) as client:
        semaphore = asyncio.Semaphore(max_concurrency)

        async def get_embedding_with_semaphore(text: str) -> Optional[List[float]]:
            async with semaphore:
                return await _get_single_embedding(client, model, text, api_key)

        tasks = [get_embedding_with_semaphore(text) for text in valid_inputs]
        embeddings = await asyncio.gather(*tasks)

        valid_embeddings = [emb for emb in embeddings if emb is not None]

        if len(valid_embeddings) != len(valid_inputs):
            logger.warning(
                f"Only {len(valid_embeddings)}/{len(valid_inputs)} embeddings succeeded"
            )

        if not valid_embeddings:
            logger.error("All embedding requests failed")
            return None if is_single else []

        if is_single:
            return valid_embeddings[0] if valid_embeddings else None
        else:
            # Pad with None to maintain original indices
            result = [None] * len(input_texts)
            for idx, emb in zip(valid_indices, valid_embeddings):
                result[idx] = emb
            return result


async def rerank(
    query: str,
    documents: List[str],
    model: Optional[str] = None,
    top_n: Optional[int] = None,
    return_documents: bool = False,
    api_key: Optional[str] = None,
) -> Optional[List[Dict[str, Any]]]:
    """
    Rerank documents based on query relevance.

    Args:
        query: Search query
        documents: List of documents to rerank
        model: Model name (default: Qwen/Qwen3-Reranker-8B)
        top_n: Number of top results to return
        return_documents: Whether to include documents in results
        api_key: API key (default: from SILICON_FLOW_API_KEY env)

    Returns:
        List of dicts with 'index' and 'score', sorted by score descending
    """
    model = normalize_model_name(model or DEFAULT_RERANKER_MODEL)
    api_key = api_key or SILICON_FLOW_API_KEY

    if not api_key:
        logger.error("SILICON_FLOW_API_KEY not set")
        raise ValueError(
            "API key is required. Set SILICON_FLOW_API_KEY environment variable."
        )

    if not documents:
        logger.warning("Empty documents list")
        return []

    url = "https://api.siliconflow.cn/v1/rerank"
    payload = {
        "model": model,
        "query": query,
        "documents": documents,
    }

    if top_n is not None:
        payload["top_n"] = top_n

    if return_documents:
        payload["return_documents"] = return_documents

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    async def api_call():
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(60.0), trust_env=False
        ) as client:
            response = await client.post(url, json=payload, headers=headers)
            response.raise_for_status()
            return response.json()

    try:
        logger.info(f"Reranking {len(documents)} documents with query: {query[:50]}...")

        result = await _retry_on_exception(api_call, max_retries=3, delay=2, backoff=2)

        if "results" in result:
            results = result["results"]
            reranked_results = []

            for item in results:
                if isinstance(item, dict):
                    index = item.get("index", -1)
                    score = item.get("score") or item.get("relevance_score", 0.0)

                    result_dict = {
                        "index": index,
                        "score": float(score),
                        "relevance_score": float(score),  # For compatibility
                    }

                    if return_documents and 0 <= index < len(documents):
                        result_dict["document"] = documents[index]

                    reranked_results.append(result_dict)

            # Sort by score descending
            reranked_results.sort(key=lambda x: x["score"], reverse=True)

            logger.info(f"Successfully reranked {len(reranked_results)} documents")
            return reranked_results
        else:
            logger.error(f"Invalid response format - missing 'results' field: {result}")
            return None

    except Exception as e:
        logger.error(f"Failed to rerank documents after all retries: {e}")
        return None
