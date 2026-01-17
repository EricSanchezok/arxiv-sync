#!/usr/bin/env python3
"""
ArXiv Sync Service - Main entry point

Usage:
    python -m src.main          # Run continuous sync service
    python -m src.main --once   # Run single sync cycle and exit
"""

import argparse
import asyncio
import sys

from .config import Config
from .logger import get_logger
from .sync_service import SyncService


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="ArXiv paper sync service to Zilliz Cloud"
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run single sync cycle and exit (default: run continuously)",
    )
    parser.add_argument("--log-file", type=str, help="Optional log file path")
    args = parser.parse_args()

    # Setup logger
    logger = get_logger("main")
    if args.log_file:
        logger.add_file_handler(args.log_file)

    # Load and validate config
    config = Config.from_env()
    missing = config.validate()

    if missing:
        logger.error(f"Missing required config: {', '.join(missing)}")
        logger.error("Please set these environment variables in .env file")
        sys.exit(1)

    # Run service
    try:
        asyncio.run(run_service(config, args.once))
    except KeyboardInterrupt:
        logger.info("Service stopped by user")
    except Exception as e:
        logger.error(f"Service failed: {e}")
        sys.exit(1)


async def run_service(config: Config, once: bool = False):
    """Run the sync service."""
    logger = get_logger("main")
    logger.info("=" * 50)
    logger.info("ArXiv Sync Service Starting")
    logger.info("=" * 50)

    service = SyncService(config)

    try:
        if once:
            # Single sync cycle
            await service._sync_historical()
            logger.info("Single sync cycle completed")
        else:
            # Continuous mode
            await service.run()
    finally:
        await service.close()


if __name__ == "__main__":
    main()
