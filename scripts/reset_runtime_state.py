#!/usr/bin/env python3
"""Development helper: clear runtime logs while keeping baseline data intact."""
import argparse
import sys

from src.utils.runtime_state import reset_runtime_state


def main() -> int:
    parser = argparse.ArgumentParser(description="Reset runtime logs and derived artifacts.")
    parser.add_argument("--confirm-reset", action="store_true", help="Required flag to perform destructive cleanup.")
    parser.add_argument("--skip-file-cleanup", action="store_true", help="Keep generated CSV/JSON files and only purge DB rows.")
    args = parser.parse_args()

    if not args.confirm_reset:
        parser.error("This script is destructive. Pass --confirm-reset to proceed.")

    reset_runtime_state(remove_files=not args.skip_file_cleanup)
    print("Runtime logs and derived tables cleared.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
