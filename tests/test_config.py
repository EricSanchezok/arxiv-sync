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
    assert config.embedding_dimension == 4096


def test_config_validate_missing():
    """Test validation with missing fields."""
    config = Config()
    missing = config.validate()

    assert len(missing) == 4
    assert any("ZILLIZ_TOKEN" in m for m in missing)
    assert any("EMBEDDING_API_KEY" in m for m in missing)


def test_config_validate_complete():
    """Test validation with all fields set."""
    config = Config(
        zilliz_token="test_token",
        embedding_api_key="test_key",
        embedding_base_url="https://example.com",
        embedding_model_name="test_model",
    )
    missing = config.validate()

    assert len(missing) == 0


def test_config_from_env(monkeypatch):
    """Test loading config from environment variables."""
    monkeypatch.setenv("ZILLIZ_TOKEN", "env_token")
    monkeypatch.setenv("EMBEDDING_API_KEY", "env_key")
    monkeypatch.setenv("EMBEDDING_BASE_URL", "https://env.example.com")
    monkeypatch.setenv("EMBEDDING_MODEL_NAME", "env_model")
    monkeypatch.setenv("SYNC_INTERVAL_MINUTES", "30")
    monkeypatch.setenv("ROLLBACK_DAYS", "14")

    config = Config.from_env()

    assert config.zilliz_token == "env_token"
    assert config.embedding_api_key == "env_key"
    assert config.embedding_base_url == "https://env.example.com"
    assert config.embedding_model_name == "env_model"
    assert config.sync_interval_minutes == 30
    assert config.rollback_days == 14


def test_config_fallback_env_vars(monkeypatch):
    """Test fallback environment variable names."""
    monkeypatch.setenv("ARXIV_DATABASE_TOKEN", "fallback_token")
    monkeypatch.setenv("QZ_API_KEY", "fallback_key")
    monkeypatch.setenv("QWEN3_EMBEDDING_8B_URL", "https://fallback.example.com")
    monkeypatch.setenv("QWEN3_EMBEDDING_8B_NAME", "fallback_model")

    # Clear primary env vars
    monkeypatch.delenv("ZILLIZ_TOKEN", raising=False)
    monkeypatch.delenv("EMBEDDING_API_KEY", raising=False)
    monkeypatch.delenv("EMBEDDING_BASE_URL", raising=False)
    monkeypatch.delenv("EMBEDDING_MODEL_NAME", raising=False)

    config = Config.from_env()

    assert config.zilliz_token == "fallback_token"
    assert config.embedding_api_key == "fallback_key"
