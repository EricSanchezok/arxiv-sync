"""
Sync Service - Core synchronization logic for arXiv papers

Key improvements over the original:
1. Fixed bug where new day's papers were not detected
2. Simplified architecture with clearer state management
3. Better separation between historical sync and continuous monitoring
"""

import asyncio
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import List, Optional, Tuple

from .arxiv_fetcher import (
    ArxivFetcher,
    ArxivRateLimitError,
    ArxivTransientError,
)
from .config import Config
from .database import ZillizDatabase
from .logger import get_logger
from .models import ArxivPaper
from . import siliconflow


@dataclass
class SyncStats:
    """Statistics for sync operations."""

    service_start_time: str = ""
    total_sync_cycles: int = 0
    total_fetched: int = 0
    total_embedded: int = 0
    total_saved: int = 0
    total_skipped: int = 0
    failed_embeddings: int = 0
    failed_saves: int = 0
    arxiv_rate_limits: int = 0
    arxiv_transient_failures: int = 0
    arxiv_retry_attempts: int = 0
    days_processed: int = 0
    last_sync_time: Optional[str] = None

    def __post_init__(self):
        if not self.service_start_time:
            self.service_start_time = datetime.now().isoformat()


@dataclass
class DayStats:
    """Statistics for a single day's sync."""

    date: str
    fetched: int = 0
    existing: int = 0
    new: int = 0
    embedded: int = 0
    saved: int = 0
    failed_embeddings: int = 0
    failed_saves: int = 0
    fetch_attempts: int = 0
    rate_limited: bool = False
    transient_failure: bool = False
    error: Optional[str] = None


class SyncService:
    """
    ArXiv synchronization service.

    Architecture:
    1. On startup, catch up any missed historical dates
    2. Then continuously monitor for new papers

    Key fix: The service now properly re-evaluates the current date
    on each monitoring cycle, ensuring new days are detected correctly.
    """

    def __init__(self, config: Config):
        self.logger = get_logger("SyncService")
        self.config = config
        self._closed = False

        # Initialize components
        self.fetcher = ArxivFetcher(
            page_size=config.arxiv_page_size,
            delay_seconds=config.arxiv_delay_seconds,
            num_retries=config.arxiv_num_retries,
            retry_count=config.arxiv_retry_count,
            retry_backoff_seconds=config.arxiv_retry_backoff_seconds,
            retry_backoff_max_seconds=config.arxiv_retry_backoff_max_seconds,
        )
        self.database = ZillizDatabase(
            base_url=config.zilliz_base_url,
            token=config.zilliz_token,
            collection_name=config.collection_name,
        )

        # Store embedding model name for SiliconFlow
        self.embedding_model = config.embedding_model

        # Statistics
        self.stats = SyncStats()

        self.logger.info("SyncService initialized")

    async def run(self):
        """
        Main entry point - run the sync service continuously.

        Flow:
        1. Catch up historical dates (from last known date to today)
        2. Monitor current day continuously
        3. When a new day starts, go back to step 1
        """
        self.logger.info("Starting ArXiv sync service...")

        while True:
            try:
                # Step 1: Catch up any missed dates
                await self._sync_historical()

                # Step 2: Monitor current day
                # This returns when a new day is detected
                await self._monitor_current_day()

                # New day detected, loop back to catch up
                self.logger.info("New day detected, starting new sync cycle...")

            except Exception as e:
                self.logger.error(f"Service error: {e}")
                self.logger.info("Waiting 1 hour before retrying...")
                await asyncio.sleep(3600)

    async def _sync_historical(self):
        """Sync historical dates that may have been missed."""
        self.stats.total_sync_cycles += 1

        # Get latest date in database
        latest_date = await self.database.get_latest_date()

        if latest_date is None:
            # No data in database, start from rollback_days ago
            latest_date = datetime.now() - timedelta(days=self.config.rollback_days)
            self.logger.info(
                f"No existing data, starting from {latest_date.strftime('%Y-%m-%d')}"
            )

        # Generate date range to sync
        dates = self._generate_date_range(latest_date)

        if not dates:
            self.logger.info("No historical dates to sync")
            return

        self.logger.info(f"Syncing {len(dates)} historical dates")

        for i, target_date in enumerate(dates, 1):
            self.logger.info(
                f"Processing date {i}/{len(dates)}: {target_date.strftime('%Y-%m-%d')}"
            )

            day_stats = await self._process_date(target_date)
            self.stats.days_processed += 1

            self.logger.info(
                f"Day stats: fetched={day_stats.fetched}, new={day_stats.new}, saved={day_stats.saved}"
            )

        self.stats.last_sync_time = datetime.now().isoformat()
        self.logger.info("Historical sync completed")

    async def _monitor_current_day(self):
        """
        Continuously monitor current day for new papers.

        KEY FIX: Instead of caching `today` at the start, we now
        re-evaluate the current date on each iteration. This ensures
        we detect when the calendar day changes.
        """
        self.logger.info("Starting continuous monitoring...")

        # Track the day we're monitoring
        monitoring_date = datetime.now().replace(
            hour=0, minute=0, second=0, microsecond=0
        )

        while True:
            try:
                # Process current monitoring date
                day_stats = await self._process_date(monitoring_date)

                if day_stats.saved > 0:
                    self.logger.info(
                        f"Saved {day_stats.saved} new papers for {monitoring_date.strftime('%Y-%m-%d')}"
                    )
                else:
                    self.logger.info(
                        f"No new papers for {monitoring_date.strftime('%Y-%m-%d')}"
                    )

                # Wait before next check
                self.logger.info(
                    f"Waiting {self.config.sync_interval_minutes} minutes..."
                )
                await asyncio.sleep(self.config.sync_interval_minutes * 60)

                # KEY FIX: Check if we've moved to a new day
                current_date = datetime.now().replace(
                    hour=0, minute=0, second=0, microsecond=0
                )

                if current_date > monitoring_date:
                    # New day! Return to trigger historical sync
                    # This will catch up the previous day(s) if needed
                    self.logger.info(f"New day: {current_date.strftime('%Y-%m-%d')}")
                    return

            except Exception as e:
                self.logger.error(f"Error in monitoring loop: {e}")
                await asyncio.sleep(self.config.sync_interval_minutes * 60)

    async def _process_date(self, target_date: datetime) -> DayStats:
        """
        Process papers for a single date.

        Steps:
        1. Fetch all papers from arXiv for this date
        2. Filter out papers that already exist in database
        3. Generate embeddings for new papers
        4. Save to database
        """
        day_stats = DayStats(date=target_date.strftime("%Y-%m-%d"))

        try:
            # Step 1: Fetch papers
            fetch_outcome = await self.fetcher.fetch_papers_with_metadata(target_date)
            papers = fetch_outcome.papers
            day_stats.fetch_attempts = fetch_outcome.attempts
            day_stats.rate_limited = fetch_outcome.rate_limited
            day_stats.transient_failure = fetch_outcome.transient_failure
            day_stats.fetched = len(papers)
            self.stats.total_fetched += len(papers)
            self.stats.arxiv_retry_attempts += max(fetch_outcome.attempts - 1, 0)

            if fetch_outcome.attempts > 1:
                self.logger.info(
                    f"Recovered arXiv fetch for {day_stats.date} after {fetch_outcome.attempts} attempts"
                )

            if not papers:
                return day_stats

            # Step 2: Filter existing papers
            paper_ids = [p.id for p in papers]
            existing_ids = await self.database.get_existing_ids(paper_ids)
            day_stats.existing = len(existing_ids)
            self.stats.total_skipped += len(existing_ids)

            new_papers = [p for p in papers if p.id not in existing_ids]
            day_stats.new = len(new_papers)

            if not new_papers:
                self.logger.debug(f"All {len(papers)} papers already exist")
                return day_stats

            # Step 3: Generate embeddings
            papers_with_embeddings = await self._generate_embeddings(new_papers)
            day_stats.embedded = len(papers_with_embeddings)
            day_stats.failed_embeddings = len(new_papers) - len(papers_with_embeddings)
            self.stats.total_embedded += len(papers_with_embeddings)
            self.stats.failed_embeddings += day_stats.failed_embeddings

            if not papers_with_embeddings:
                return day_stats

            # Step 4: Save to database
            saved = await self._save_to_database(papers_with_embeddings)
            day_stats.saved = saved
            day_stats.failed_saves = len(papers_with_embeddings) - saved
            self.stats.total_saved += saved
            self.stats.failed_saves += day_stats.failed_saves

        except ArxivRateLimitError as error:
            day_stats.fetch_attempts = error.attempts
            day_stats.rate_limited = True
            day_stats.error = str(error)
            self.stats.arxiv_rate_limits += 1
            self.stats.arxiv_retry_attempts += max(error.attempts - 1, 0)
            self.logger.error(
                f"Rate limited while processing {target_date.strftime('%Y-%m-%d')}: {error}"
            )
        except ArxivTransientError as error:
            day_stats.fetch_attempts = error.attempts
            day_stats.transient_failure = True
            day_stats.error = str(error)
            self.stats.arxiv_transient_failures += 1
            self.stats.arxiv_retry_attempts += max(error.attempts - 1, 0)
            self.logger.error(
                f"Transient arXiv failure for {target_date.strftime('%Y-%m-%d')}: {error}"
            )
        except Exception as error:
            day_stats.error = str(error)
            self.logger.error(
                f"Error processing {target_date.strftime('%Y-%m-%d')}: {error}"
            )

        return day_stats

    async def close(self) -> None:
        """Close owned resources."""
        if self._closed:
            return

        close_methods = []
        for resource in (self.fetcher, self.database):
            close_method = getattr(resource, "close", None)
            if callable(close_method):
                close_methods.append(close_method())

        self._closed = True

        if close_methods:
            results = await asyncio.gather(*close_methods, return_exceptions=True)
            for result in results:
                if isinstance(result, Exception):
                    self.logger.error(f"Error during service cleanup: {result}")

    def _generate_date_range(self, latest_date: datetime) -> List[datetime]:
        """
        Generate list of dates to sync.

        Starts from (latest_date - rollback_days) to ensure completeness,
        and goes up to today.
        """
        today = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
        start_date = latest_date - timedelta(days=self.config.rollback_days)

        dates = []
        current = start_date

        while current <= today:
            dates.append(current)
            current += timedelta(days=1)

        self.logger.info(
            f"Date range: {start_date.strftime('%Y-%m-%d')} to {today.strftime('%Y-%m-%d')} "
            f"({len(dates)} days)"
        )

        return dates

    async def _generate_embeddings(
        self, papers: List[ArxivPaper]
    ) -> List[Tuple[ArxivPaper, List[float]]]:
        """Generate embeddings for papers using SiliconFlow."""
        if not papers:
            return []

        self.logger.info(f"Generating embeddings for {len(papers)} papers...")

        # Extract texts for batch embedding
        texts = [p.embedding_text for p in papers]

        # Use SiliconFlow batch embedding
        embeddings = await siliconflow.get_embeddings(
            input_texts=texts,
            model=self.embedding_model,
            max_concurrency=self.config.embedding_concurrency,
        )

        if embeddings is None:
            self.logger.error("Embedding generation failed completely")
            return []

        # Pair papers with their embeddings
        successful: List[Tuple[ArxivPaper, List[float]]] = []
        for paper, embedding in zip(papers, embeddings):
            if embedding is not None and isinstance(embedding, list):
                successful.append((paper, embedding))

        self.logger.info(f"Generated {len(successful)}/{len(papers)} embeddings")
        return successful

    async def _save_to_database(
        self, papers_with_embeddings: List[Tuple[ArxivPaper, List[float]]]
    ) -> int:
        """Save papers to database in batches."""
        if not papers_with_embeddings:
            return 0

        total_saved = 0
        batch_size = self.config.db_batch_size

        for i in range(0, len(papers_with_embeddings), batch_size):
            batch = papers_with_embeddings[i : i + batch_size]
            papers = [p for p, _ in batch]
            embeddings = [e for _, e in batch]

            try:
                count = await self.database.upsert_papers(papers, embeddings)
                total_saved += count
                self.logger.debug(f"Batch {i // batch_size + 1}: saved {count} papers")
            except Exception as e:
                self.logger.error(f"Batch {i // batch_size + 1} failed: {e}")

        return total_saved
