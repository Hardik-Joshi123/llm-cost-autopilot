#!/usr/bin/env python3
"""PostgreSQL connectivity verification script for LLM Cost Autopilot.

Attempts a live connection to the configured PostgreSQL instance, executes
a readiness query ('SELECT version();'), reports latency, and verifies
database operational status.
"""

import sys

from llm_cost_router.database import verify_postgres_connection
from llm_cost_router.settings import get_settings


def main() -> int:
    settings = get_settings()
    masked_dsn = settings.get_postgres_dsn(mask_password=True)
    print(f"Target PostgreSQL: {masked_dsn}")
    print("Testing connection...")

    status = verify_postgres_connection(settings, timeout=settings.postgres_connect_timeout)

    if status.is_connected:
        print(f"SUCCESS: Connected to PostgreSQL database '{status.database}' on {status.host}:{status.port}")
        print(f"Server version: {status.server_version}")
        print(f"Round-trip latency: {status.latency_ms:.2f} ms")
        return 0
    else:
        print(f"FAILED: Unable to connect to PostgreSQL database '{status.database}' on {status.host}:{status.port}")
        print(f"Error: {status.error}")
        if status.latency_ms is not None:
            print(f"Elapsed time: {status.latency_ms:.2f} ms")
        return 1


if __name__ == "__main__":
    sys.exit(main())
