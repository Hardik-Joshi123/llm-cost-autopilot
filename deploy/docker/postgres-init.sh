#!/bin/sh
# The official image executes this only when initializing an empty PGDATA.
(
set -eu
password() {
    value=$(cat "$1")
    case "$value" in
        ''|*[!a-fA-F0-9]*) return 1 ;;
    esac
    [ "${#value}" -ge 64 ] && [ "${#value}" -le 128 ] || return 1
    printf '%s' "$value"
}

if ! password /run/secrets/postgres_super_password >/dev/null ||
   ! pg_migration=$(password /run/secrets/postgres_migration_password) ||
   ! pg_runtime=$(password /run/secrets/postgres_runtime_password) ||
   [ "$pg_migration" = "$pg_runtime" ] ||
   [ "$pg_migration" = "$POSTGRES_PASSWORD" ] ||
   [ "$pg_runtime" = "$POSTGRES_PASSWORD" ]; then
    echo 'Three distinct generated PostgreSQL role secrets are required.' >&2
    exit 1
fi

export pg_migration pg_runtime
psql --no-psqlrc -q -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" <<'SQL'
\getenv migration_password pg_migration
\getenv runtime_password pg_runtime
BEGIN;
CREATE ROLE autopilot_migrate LOGIN NOSUPERUSER NOCREATEROLE NOCREATEDB NOREPLICATION PASSWORD :'migration_password';
CREATE ROLE autopilot_app LOGIN NOSUPERUSER NOCREATEROLE NOCREATEDB NOREPLICATION PASSWORD :'runtime_password';
REVOKE ALL ON DATABASE llm_cost_autopilot FROM PUBLIC;
GRANT CONNECT ON DATABASE llm_cost_autopilot TO autopilot_app;
ALTER DATABASE llm_cost_autopilot OWNER TO autopilot_migrate;
REVOKE ALL ON SCHEMA public FROM PUBLIC;
GRANT USAGE ON SCHEMA public TO autopilot_app;
ALTER DEFAULT PRIVILEGES FOR ROLE autopilot_migrate IN SCHEMA public
    GRANT SELECT, INSERT, UPDATE, DELETE ON TABLES TO autopilot_app;
ALTER DEFAULT PRIVILEGES FOR ROLE autopilot_migrate IN SCHEMA public
    GRANT USAGE, SELECT ON SEQUENCES TO autopilot_app;
COMMIT;
SQL
)
