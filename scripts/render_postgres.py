"""Copy a quiesced Render PostgreSQL database to the hosted Neon database."""

import re
from contextlib import closing
from tempfile import TemporaryFile
from typing import cast
from uuid import UUID

from alembic import command
from alembic.migration import MigrationContext
from alembic.script import ScriptDirectory
from psycopg2.extensions import cursor, parse_dsn
from psycopg2 import connect
from pydantic import SecretStr
from sqlalchemy import MetaData, create_engine, func, select, text
from sqlalchemy.pool import NullPool

from llm_cost_router.database.identity_models import ApiCredential
from llm_cost_router.database.session import create_database_url
from llm_cost_router.deployment import _MIGRATION_LOCK, _alembic, _database
from llm_cost_router.settings import Settings


NEON_HOST = re.compile(r"ep-[a-z0-9-]+(?:\.[a-z0-9-]+)+\.neon\.tech", re.ASCII)
TLS = {"sslmode": "verify-full", "sslrootcert": "/etc/ssl/certs/ca-certificates.crt", "channel_binding": "require"}


def probe_neon(target: Settings) -> None:
    """Classify connection failures without emitting a connection string or exception body."""
    try:
        with closing(connect(**target.get_postgres_connection_params(), **TLS)) as connection:
            with connection.cursor() as query:
                query.execute("SELECT 1")
    except Exception as error:
        message = str(error).casefold()
        patterns = {
            "password authentication failed": "credential rejected",
            "channel binding": "channel binding unavailable",
            "root certificate file": "trust store unavailable",
            "certificate verify failed": "TLS certificate verification failed",
            "could not translate host name": "DNS lookup failed",
            "timeout": "connection timed out",
            "network is unreachable": "network route unavailable",
            "connection refused": "connection refused",
            "endpoint id is not specified": "endpoint routing information unavailable",
            "server closed the connection unexpectedly": "remote connection closed",
        }
        reason = next((label for match, label in patterns.items() if match in message), type(error).__name__)
        print(f"Neon connectivity probe failed: {reason}.", flush=True)
    else:
        print("Neon connectivity probe passed with verified TLS.", flush=True)


def neon_settings(source: Settings, dsn: str) -> Settings:
    credentials = parse_dsn(dsn)
    host = credentials.get("host", "")
    if not NEON_HOST.fullmatch(host) or "-pooler." in host or credentials.get("port", "5432") != "5432":
        raise ValueError("Configure a direct Neon PostgreSQL endpoint.")
    return source.model_copy(update={
        "postgres_host": host,
        "postgres_port": 5432,
        "postgres_db": credentials["dbname"],
        "postgres_user": credentials["user"],
        "postgres_password": SecretStr(credentials["password"]),
    })


def copy_to_neon(source: Settings, target: Settings, verifier: str) -> None:
    """Initialize an empty target atomically or validate an already copied target."""
    credential_id, digest = verifier.split(":", 1)
    credential = select(ApiCredential.verifier).where(ApiCredential.id == UUID(hex=credential_id))
    source_engine = _database(source)
    target_engine = create_engine(create_database_url(target), poolclass=NullPool, hide_parameters=True,
                                  connect_args=TLS)
    try:
        with target_engine.begin() as destination:
            print("Neon TLS connection verified.", flush=True)
            destination.execute(text("SET LOCAL lock_timeout = '15s'"))
            destination.execute(text("SELECT pg_advisory_xact_lock(:lock)"), {"lock": _MIGRATION_LOCK})
            migration = _alembic(target)
            expected = tuple(ScriptDirectory.from_config(migration).get_heads())
            installed = MigrationContext.configure(destination).get_current_heads()
            if installed == expected and destination.scalar(credential) == digest:
                return
            if installed:
                raise ValueError("Neon destination is already initialized with different data.")

            migration.attributes["connection"] = destination
            command.upgrade(migration, "head")
            print("Neon migration schema prepared.", flush=True)
            with source_engine.connect().execution_options(isolation_level="REPEATABLE READ") as origin:
                origin.execute(text("SET TRANSACTION READ ONLY"))
                if MigrationContext.configure(origin).get_current_heads() != expected or origin.scalar(credential) != digest:
                    raise ValueError("Source schema or workspace credential does not match.")
                print("Render source schema and credential verified.", flush=True)
                source_schema, target_schema = MetaData(), MetaData()
                source_schema.reflect(bind=origin, schema="public")
                target_schema.reflect(bind=destination, schema="public")
                if source_schema.tables.keys() != target_schema.tables.keys():
                    raise ValueError("Source and target tables differ.")
                quote = destination.dialect.identifier_preparer.quote_identifier
                copied, rows = 0, 0
                with cast(cursor, origin.connection.cursor()) as reader, cast(cursor, destination.connection.cursor()) as writer:
                    for table in target_schema.sorted_tables:
                        if table.name == "alembic_version":
                            continue
                        columns = tuple(table.columns.keys())
                        if set(columns) != set(source_schema.tables[table.key].columns.keys()):
                            raise ValueError("Source and target columns differ.")
                        name = f'public.{quote(table.name)}'
                        fields = ", ".join(map(quote, columns))
                        with TemporaryFile(mode="w+b") as data:
                            reader.copy_expert(f"COPY {name} ({fields}) TO STDOUT", data)
                            data.seek(0)
                            writer.copy_expert(f"COPY {name} ({fields}) FROM STDIN", data)
                        source_count = origin.scalar(select(func.count()).select_from(table))
                        target_count = destination.scalar(select(func.count()).select_from(table))
                        if source_count is None or source_count != target_count:
                            raise ValueError("Copied row count differs from source.")
                        copied += 1
                        rows += source_count
                    for sequence in origin.dialect.get_sequence_names(origin, schema="public"):
                        sequence_name = f'public.{quote(sequence)}'
                        reader.execute(f"SELECT last_value, is_called FROM {sequence_name}")
                        last_value, is_called = reader.fetchone()
                        writer.execute("SELECT setval(%s::regclass, %s, %s)", (sequence_name, last_value, is_called))
                if destination.scalar(credential) != digest:
                    raise ValueError("Copied workspace credential failed verification.")
        print(f"Neon migration verified {copied} tables and {rows} rows.", flush=True)
    finally:
        source_engine.dispose()
        target_engine.dispose()
