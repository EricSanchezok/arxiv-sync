"""Tests for Config class."""

import os

import pytest

from src.config import Config


def test_config_defaults():
    """Test Config default values."""
    config = Config()

    assert config.sync_interval_minutes == 15
    assert config.rollback_days == 7
    assert config.embedding_concurrency == 8
    assert config.db_batch_size == 64
    assert config.arxiv_page_size == 100
    assert config.arxiv_delay_seconds == 3.0
    assert config.arxiv_num_retries == 3
    assert config.arxiv_retry_count == 2
    assert config.arxiv_retry_backoff_seconds == 30
    assert config.arxiv_retry_backoff_max_seconds == 300
    assert config.embedding_dimension == 4096
    assert config.embedding_model == "Qwen/Qwen3-Embedding-8B"
    assert config.reranker_model == "Qwen/Qwen3-Reranker-8B"


def test_config_validate_missing():
    """Test validation with missing fields."""
    config = Config()
    missing = config.validate()

    assert len(missing) == 2
    assert any("ZILLIZ_TOKEN" in m for m in missing)
    assert any("SILICON_FLOW_API_KEY" in m for m in missing)


def test_config_validate_complete():
    """Test validation with all fields set."""
    config = Config(
        zilliz_token="test_token",
        siliconflow_api_key="test_key",
    )
    missing = config.validate()

    assert len(missing) == 0


def test_config_from_env(monkeypatch):
    """Test loading config from environment variables."""
    monkeypatch.setenv("ZILLIZ_TOKEN", "env_token")
    monkeypatch.setenv("SILICON_FLOW_API_KEY", "env_key")
    monkeypatch.setenv("EMBEDDING_MODEL", "custom-embedding-model")
    monkeypatch.setenv("RERANKER_MODEL", "custom-reranker-model")
    monkeypatch.setenv("SYNC_INTERVAL_MINUTES", "30")
    monkeypatch.setenv("ROLLBACK_DAYS", "14")
    monkeypatch.setenv("ARXIV_PAGE_SIZE", "150")
    monkeypatch.setenv("ARXIV_DELAY_SECONDS", "4.5")
    monkeypatch.setenv("ARXIV_NUM_RETRIES", "5")
    monkeypatch.setenv("ARXIV_RETRY_COUNT", "4")
    monkeypatch.setenv("ARXIV_RETRY_BACKOFF_SECONDS", "45")
    monkeypatch.setenv("ARXIV_RETRY_BACKOFF_MAX_SECONDS", "600")

    config = Config.from_env()

    assert config.zilliz_token == "env_token"
    assert config.siliconflow_api_key == "env_key"
    assert config.embedding_model == "custom-embedding-model"
    assert config.reranker_model == "custom-reranker-model"
    assert config.sync_interval_minutes == 30
    assert config.rollback_days == 14
    assert config.arxiv_page_size == 150
    assert config.arxiv_delay_seconds == 4.5
    assert config.arxiv_num_retries == 5
    assert config.arxiv_retry_count == 4
    assert config.arxiv_retry_backoff_seconds == 45
    assert config.arxiv_retry_backoff_max_seconds == 600


def test_config_fallback_env_vars(monkeypatch):
    """Test fallback environment variable names."""
    monkeypatch.setenv("ARXIV_DATABASE_TOKEN", "fallback_token")
    monkeypatch.setenv("SILICON_FLOW_API_KEY", "test_key")

    # Clear primary env vars
    monkeypatch.delenv("ZILLIZ_TOKEN", raising=False)

    config = Config.from_env()

    assert config.zilliz_token == "fallback_token"
