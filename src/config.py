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

    # SiliconFlow API
    siliconflow_api_key: str = ""
    embedding_model: str = "Qwen/Qwen3-Embedding-8B"
    reranker_model: str = "Qwen/Qwen3-Reranker-8B"
    embedding_dimension: int = 4096
    embedding_concurrency: int = 8

    # Sync settings
    sync_interval_minutes: int = 15
    rollback_days: int = 7
    db_batch_size: int = 64

    # arXiv fetch settings
    arxiv_page_size: int = 100
    arxiv_delay_seconds: float = 3.0
    arxiv_num_retries: int = 3
    arxiv_retry_count: int = 2
    arxiv_retry_backoff_seconds: int = 30
    arxiv_retry_backoff_max_seconds: int = 300

    # API Server settings
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    @classmethod
    def from_env(cls) -> "Config":
        """Load configuration from environment variables."""
        return cls(
            # Zilliz
            zilliz_token=os.getenv(
                "ZILLIZ_TOKEN", os.getenv("ARXIV_DATABASE_TOKEN", "")
            ),
            # SiliconFlow
            siliconflow_api_key=os.getenv("SILICON_FLOW_API_KEY", ""),
            embedding_model=os.getenv("EMBEDDING_MODEL", "Qwen/Qwen3-Embedding-8B"),
            reranker_model=os.getenv("RERANKER_MODEL", "Qwen/Qwen3-Reranker-8B"),
            embedding_concurrency=int(
                os.getenv("SILICON_FLOW_EMBEDDING_MAX_CONCURRENCY", "8")
            ),
            # Sync settings
            sync_interval_minutes=int(os.getenv("SYNC_INTERVAL_MINUTES", "15")),
            rollback_days=int(os.getenv("ROLLBACK_DAYS", "7")),
            db_batch_size=int(os.getenv("DB_BATCH_SIZE", "64")),
            # arXiv fetch settings
            arxiv_page_size=int(os.getenv("ARXIV_PAGE_SIZE", "100")),
            arxiv_delay_seconds=float(os.getenv("ARXIV_DELAY_SECONDS", "3.0")),
            arxiv_num_retries=int(os.getenv("ARXIV_NUM_RETRIES", "3")),
            arxiv_retry_count=int(os.getenv("ARXIV_RETRY_COUNT", "2")),
            arxiv_retry_backoff_seconds=int(
                os.getenv("ARXIV_RETRY_BACKOFF_SECONDS", "30")
            ),
            arxiv_retry_backoff_max_seconds=int(
                os.getenv("ARXIV_RETRY_BACKOFF_MAX_SECONDS", "300")
            ),
            # API Server
            api_host=os.getenv("API_HOST", "0.0.0.0"),
            api_port=int(os.getenv("API_PORT", "8000")),
        )

    def validate(self) -> list[str]:
        """Validate required configuration. Returns list of missing fields."""
        missing = []
        if not self.zilliz_token:
            missing.append("ZILLIZ_TOKEN or ARXIV_DATABASE_TOKEN")
        if not self.siliconflow_api_key:
            missing.append("SILICON_FLOW_API_KEY")
        return missing

    def validate_api(self) -> list[str]:
        """Validate configuration for API server. Returns list of missing fields."""
        return self.validate()
