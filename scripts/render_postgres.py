"""Validate the direct Neon connection and configure certificate-verified TLS."""

import re

from psycopg2.extensions import parse_dsn


NEON_HOST = re.compile(r"ep-[a-z0-9-]+(?:\.[a-z0-9-]+)+\.neon\.tech", re.ASCII)


def neon_environment(dsn: str) -> dict[str, str]:
    credentials = parse_dsn(dsn)
    host = credentials.get("host", "")
    if not NEON_HOST.fullmatch(host) or "-pooler." in host or credentials.get("port", "5432") != "5432":
        raise ValueError("Configure a direct Neon PostgreSQL endpoint.")
    return {
        "POSTGRES_HOST": host,
        "POSTGRES_PORT": "5432",
        "POSTGRES_DB": credentials["dbname"],
        "POSTGRES_USER": credentials["user"],
        "POSTGRES_PASSWORD": credentials["password"],
        "PGSSLMODE": "verify-full",
        "PGSSLROOTCERT": "/etc/ssl/certs/ca-certificates.crt",
        "PGCHANNELBINDING": "require",
    }
