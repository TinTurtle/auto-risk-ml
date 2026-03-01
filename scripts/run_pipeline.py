#!/usr/bin/env python3
"""Entrypoint: full pipeline — drift check -> decide -> retrain -> evaluate -> promote."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.monitoring.controller import check_drift_and_retrain
from src.utils.logger import get_logger

logger = get_logger(__name__)


def run_drift():
    from scripts.run_drift_check import main as drift_main
    drift_main()
    return None  # controller reads from DB


def run_retrain():
    from scripts.run_retrain import main as retrain_main
    retrain_main()
    return {}


def main():
    result = check_drift_and_retrain(
        run_drift_fn=run_drift,
        run_retrain_fn=run_retrain,
    )
    logger.info("Pipeline result: %s", result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
