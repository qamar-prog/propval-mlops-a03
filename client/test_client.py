"""Standalone HTTP checks against the PropVal FastAPI service."""

from __future__ import annotations

import argparse


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify PropVal FastAPI endpoints.")
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8000",
        help="FastAPI base URL (default: http://127.0.0.1:8000).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    print(f"Target: {args.base_url}")
