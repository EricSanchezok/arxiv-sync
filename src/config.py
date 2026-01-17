"""
Configuration for arxiv-sync service
"""

import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


@dataclass
class Config:
    """Service configuration loaded from environment."""

    # Zilliz Cloud
    zilliz_base_url: str = (
        "https://in05-e19627add94a9fa.serverless.ali-cn-hangzhou.cloud.zilliz.com.cn"
    )
    zilliz_token: str = ""
    collection_name: str = "arxiv_papers"

    # Embedding API
    embedding_api_key: str = ""
    embedding_base_url: str = ""
    embedding_model_name: str = ""
    embedding_dimension: int = 4096

    # Sync settings
    sync_interval_minutes: int = 15
    rollback_days: int = 7
    embedding_concurrency: int = 8
    db_batch_size: int = 64

    # Retry settings
    historical_retry_count: int = 3
    historical_retry_interval: int = 30  # seconds

    @classmethod
    def from_env(cls) -> "Config":
        """Load configuration from environment variables."""
        return cls(
            # Zilliz
            zilliz_token=os.getenv(
                "ZILLIZ_TOKEN", os.getenv("ARXIV_DATABASE_TOKEN", "")
            ),
            # Embedding
            embedding_api_key=os.getenv(
                "EMBEDDING_API_KEY", os.getenv("QZ_API_KEY", "")
            ),
            embedding_base_url=os.getenv(
                "EMBEDDING_BASE_URL", os.getenv("QWEN3_EMBEDDING_8B_URL", "")
            ),
            embedding_model_name=os.getenv(
                "EMBEDDING_MODEL_NAME", os.getenv("QWEN3_EMBEDDING_8B_NAME", "")
            ),
            # Sync settings
            sync_interval_minutes=int(os.getenv("SYNC_INTERVAL_MINUTES", "15")),
            rollback_days=int(os.getenv("ROLLBACK_DAYS", "7")),
            embedding_concurrency=int(os.getenv("EMBEDDING_CONCURRENCY", "8")),
            db_batch_size=int(os.getenv("DB_BATCH_SIZE", "64")),
        )

    def validate(self) -> list[str]:
        """Validate required configuration. Returns list of missing fields."""
        missing = []
        if not self.zilliz_token:
            missing.append("ZILLIZ_TOKEN or ARXIV_DATABASE_TOKEN")
        if not self.embedding_api_key:
            missing.append("EMBEDDING_API_KEY or QZ_API_KEY")
        if not self.embedding_base_url:
            missing.append("EMBEDDING_BASE_URL or QWEN3_EMBEDDING_8B_URL")
        if not self.embedding_model_name:
            missing.append("EMBEDDING_MODEL_NAME or QWEN3_EMBEDDING_8B_NAME")
        return missing
