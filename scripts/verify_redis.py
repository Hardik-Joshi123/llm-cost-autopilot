#!/usr/bin/env python3
"""Redis connectivity verification script for LLM Cost Autopilot.

Attempts a live connection to the configured Redis instance, executes
a readiness probe ('PING') and optional version check ('INFO'), reports
latency, and verifies Redis operational status.
"""

import sys

from llm_cost_router.cache import verify_redis_connection
from llm_cost_router.settings import get_settings


def main() -> int:
    settings = get_settings()
    masked_url = settings.get_redis_url(mask_password=True)
    print(f"Target Redis: {masked_url}")
    print("Testing connection...")

    status = verify_redis_connection(settings, timeout=settings.redis_connect_timeout)

    if status.is_connected:
        print(f"SUCCESS: Connected to Redis database {status.db} on {status.host}:{status.port}")
        print(f"Server version: {status.server_version}")
        print(f"Round-trip latency: {status.latency_ms:.2f} ms")
        return 0
    else:
        print(f"FAILED: Unable to connect to Redis database {status.db} on {status.host}:{status.port}")
        print(f"Error: {status.error}")
        if status.latency_ms is not None:
            print(f"Elapsed time: {status.latency_ms:.2f} ms")
        return 1


if __name__ == "__main__":
    sys.exit(main())
