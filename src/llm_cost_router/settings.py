from functools import lru_cache
from pathlib import Path
from typing import Any, Literal
from uuid import UUID

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Base repository root discovery: 2 levels up from src/llm_cost_router/settings.py
_DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Centralized, typed, validated application configuration for LLM Cost Autopilot."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        hide_input_in_errors=True,
        case_sensitive=False,
        extra="ignore",
    )

    # --- Application Metadata ---
    app_name: str = Field(
        default="llm-cost-autopilot",
        description="Application service name",
    )
    environment: Literal["development", "testing", "staging", "production"] = Field(
        default="development",
        description="Deployment runtime environment tier",
    )
    debug: bool = Field(
        default=False,
        description="Enable debug mode and verbose execution",
    )
    api_host: str = Field(
        default="0.0.0.0",
        description="FastAPI ASGI server host address",
    )
    api_port: int = Field(
        default=8000,
        ge=1,
        le=65535,
        description="FastAPI ASGI server HTTP port",
    )

    # --- LLM Provider Credentials & Timeouts ---
    openai_api_key: SecretStr | None = Field(
        default=None,
        description="OpenAI API authentication key",
    )
    anthropic_api_key: SecretStr | None = Field(
        default=None,
        description="Anthropic API authentication key",
    )
    gemini_api_key: SecretStr | None = Field(
        default=None,
        description="Google Gemini GenAI authentication key",
    )
    ollama_base_url: str = Field(
        default="http://localhost:11434",
        description="Base URL for local or remote Ollama server instance",
    )
    provider_timeout_seconds: float = Field(
        default=30.0,
        gt=0.0,
        description="Default timeout in seconds for upstream LLM provider API requests",
    )
    pricing_config_path: Path | None = Field(
        default=None, description="Trusted JSON pricing activations and execution contexts loaded at startup.",
    )
    provider_ledger_enabled: bool = Field(
        default=False, description="Require durable PostgreSQL accounting before provider dispatch.",
    )

    # --- Database & Storage ---
    project_root: Path = Field(
        default=_DEFAULT_PROJECT_ROOT,
        description="Absolute path to repository project root",
    )
    db_path: Path | None = Field(
        default=None,
        description="Path to SQLite persistence database file",
    )

    # --- PostgreSQL Storage Configuration ---
    postgres_host: str = Field(
        default="localhost",
        description="PostgreSQL database server host",
    )
    postgres_port: int = Field(
        default=5432,
        ge=1,
        le=65535,
        description="PostgreSQL database server port",
    )
    postgres_db: str = Field(
        default="llm_cost_autopilot",
        description="PostgreSQL database name",
    )
    postgres_user: str = Field(
        default="postgres",
        description="PostgreSQL database user",
    )
    postgres_password: SecretStr | None = Field(
        default=None,
        description="PostgreSQL database user password",
    )
    postgres_connect_timeout: float = Field(
        default=5.0,
        gt=0.0,
        description="PostgreSQL connection timeout in seconds",
    )

    # --- Redis Cache & Coordination Configuration ---
    redis_host: str = Field(
        default="localhost",
        description="Redis server host",
    )
    redis_port: int = Field(
        default=6379,
        ge=1,
        le=65535,
        description="Redis server port",
    )
    redis_db: int = Field(
        default=0,
        ge=0,
        le=15,
        description="Redis database index (0-15)",
    )
    redis_password: SecretStr | None = Field(
        default=None,
        description="Redis authentication password",
    )
    redis_connect_timeout: float = Field(
        default=5.0,
        gt=0.0,
        description="Redis connection timeout in seconds",
    )
    redis_socket_timeout: float = Field(
        default=5.0,
        gt=0.0,
        description="Redis socket read/write timeout in seconds",
    )
    redis_ssl: bool = Field(
        default=False,
        description="Whether to use TLS/SSL for Redis connections",
    )

    # --- Routing & Task Classifier ---
    routing_config_path: Path | None = Field(
        default=None,
        description="Path to YAML routing matrix configuration",
    )
    classifier: Literal["heuristic", "sklearn"] = Field(
        default="heuristic",
        description="Classifier engine wired at application startup ('heuristic' or 'sklearn')",
    )
    classifier_model_path: Path | None = Field(
        default=None,
        description="Path to serialized scikit-learn classifier model artifact",
    )
    request_intelligence_mode: Literal["off", "shadow"] = "off"
    request_intelligence_bundle: str = Field(default="b09-v1", pattern=r"^[a-z0-9][a-z0-9-]{0,63}$")
    candidate_profile_mode: Literal["off", "shadow"] = "off"
    routing_mode: Literal["legacy", "shadow", "intelligent"] = "legacy"
    verification_mode: Literal["legacy", "off", "shadow", "selective"] = "legacy"
    verification_policy_file: Path | None = None
    recovery_mode: Literal["off", "json"] = "off"
    recovery_policy_file: Path | None = None
    reliability_mode: Literal["off", "enforce"] = "off"
    reliability_policy_file: Path | None = None
    fallback_mode: Literal["off", "json"] = "off"
    fallback_policy_file: Path | None = None
    background_job_mode: Literal["in_process", "durable"] = "in_process"
    background_payload_key: SecretStr | None = None
    background_queue_seconds: int = Field(default=900, ge=30, le=3600)
    job_idempotency_mode: Literal["off", "guarded"] = "off"
    budget_mode: Literal["off", "guarded"] = "off"
    budget_scope: str | None = None
    budget_policy_file: Path | None = None
    learning_scope: str | None = None
    learning_provenance: Literal["live", "unverified"] = "unverified"
    tenant_mode: Literal["legacy", "authenticated"] = "legacy"
    rate_limit_policy_file: Path | None = None
    security_audit_enabled: bool = False
    secret_mount: Path | None = None
    replay_keyring_file: Path | None = None
    background_keyring_file: Path | None = None
    versioned_routing_enabled: bool = False
    routing_experiment_id: UUID | None = None
    request_idempotency_mode: Literal["off", "trusted_scope", "isolated"] = "off"
    request_idempotency_scope: str | None = None
    request_idempotency_key: SecretStr | None = None
    request_replay_seconds: int = Field(default=3600, ge=30, le=86400)
    degradation_policy_file: Path | None = None
    routing_policy_file: Path | None = None
    candidate_evidence_file: Path | None = None
    default_tier: int = Field(
        default=1,
        ge=1,
        le=3,
        description="Default routing tier (1: fast/cheap, 2: balanced, 3: complex/deep)",
    )

    # --- Logging ---
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = Field(
        default="INFO",
        description="Logging verbosity level",
    )

    @model_validator(mode="after")
    def resolve_paths_and_validate_env(self) -> "Settings":
        """Resolve dynamic filesystem paths and enforce environment security constraints."""
        root = self.project_root.resolve()

        if self.secret_mount is not None:
            from llm_cost_router.auth.secrets import SECRET_FIELDS, mounted_secret

            try:
                for field in SECRET_FIELDS:
                    if field not in self.model_fields_set:
                        secret = mounted_secret(self.secret_mount, field)
                        if secret is not None:
                            object.__setattr__(self, field, secret)
            except (ValueError, OSError):
                raise ValueError("Mounted secret configuration is unavailable.") from None

        if self.db_path is None:
            object.__setattr__(self, "db_path", root / "data" / "router.db")
        else:
            object.__setattr__(self, "db_path", Path(self.db_path).resolve())

        if self.routing_config_path is None:
            object.__setattr__(self, "routing_config_path", root / "config" / "routing.yaml")
        else:
            object.__setattr__(self, "routing_config_path", Path(self.routing_config_path).resolve())

        if self.classifier_model_path is None:
            object.__setattr__(self, "classifier_model_path", root / "data" / "classifier_model.joblib")
        else:
            object.__setattr__(self, "classifier_model_path", Path(self.classifier_model_path).resolve())

        # Production security assertions
        if self.environment == "production":
            if self.debug:
                raise ValueError("Security violation: DEBUG mode must be disabled in production environment.")
            raw_pg_pw = self.get_secret_value("postgres_password")
            if raw_pg_pw is None or not raw_pg_pw.strip():
                raise ValueError(
                    "Security violation: POSTGRES_PASSWORD must be configured and non-empty in production environment."
                )
        # Redis password validation and normalization
        raw_redis_pw = self.get_secret_value("redis_password")
        if raw_redis_pw is not None and not raw_redis_pw.strip():
            if self.environment == "production":
                raise ValueError(
                    "Security violation: REDIS_PASSWORD cannot be empty or whitespace in production environment."
                )
            object.__setattr__(self, "redis_password", None)

        return self

    # --- Environment Helper Properties ---
    @property
    def is_production(self) -> bool:
        return self.environment == "production"

    @property
    def is_testing(self) -> bool:
        return self.environment == "testing"

    @property
    def is_development(self) -> bool:
        return self.environment == "development"

    def get_secret_value(self, field_name: str) -> str | None:
        """Safely extract plain-text secret value without exposing it in __repr__."""
        val = getattr(self, field_name, None)
        if isinstance(val, SecretStr):
            return val.get_secret_value()
        return val

    def get_postgres_dsn(self, mask_password: bool = True) -> str:
        """Construct PostgreSQL DSN connection string.

        Args:
            mask_password: If True (default), masks the password with '***' to prevent
                           credential leakage in logs, representation, and diagnostics.
        """
        raw_pw = self.get_secret_value("postgres_password")
        if raw_pw is not None:
            pw = "***" if mask_password else raw_pw
            auth = f"{self.postgres_user}:{pw}@"
        else:
            auth = f"{self.postgres_user}@" if self.postgres_user else ""
        return f"postgresql://{auth}{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"

    def get_postgres_connection_params(self) -> dict[str, Any]:
        """Return raw connection parameters suitable for psycopg2.connect."""
        params: dict[str, Any] = {
            "host": self.postgres_host,
            "port": self.postgres_port,
            "dbname": self.postgres_db,
            "user": self.postgres_user,
            "connect_timeout": max(1, int(self.postgres_connect_timeout)),
        }
        pw = self.get_secret_value("postgres_password")
        if pw is not None:
            params["password"] = pw
        return params

    def get_postgres_sqlalchemy_url(self, mask_password: bool = True) -> str:
        """Construct SQLAlchemy database URL using sqlalchemy.engine.URL.

        Args:
            mask_password: If True (default), masks the password with '***' to prevent
                           credential leakage in logs, representation, and diagnostics.
        """
        from sqlalchemy.engine import URL

        raw_pw = self.get_secret_value("postgres_password")
        query_params: dict[str, Any] = {}
        if self.postgres_connect_timeout > 0:
            query_params["connect_timeout"] = str(max(1, int(self.postgres_connect_timeout)))

        url = URL.create(
            drivername="postgresql+psycopg2",
            username=self.postgres_user,
            password=raw_pw,
            host=self.postgres_host,
            port=self.postgres_port,
            database=self.postgres_db,
            query=query_params,
        )
        return url.render_as_string(hide_password=mask_password)

    def get_redis_url(self, mask_password: bool = True) -> str:
        """Construct Redis connection URL.

        Args:
            mask_password: If True (default), masks the password with '***' to prevent
                           credential leakage in logs, representation, and diagnostics.
        """
        from urllib.parse import quote

        scheme = "rediss" if self.redis_ssl else "redis"
        raw_pw = self.get_secret_value("redis_password")
        if raw_pw is not None:
            pw = "***" if mask_password else quote(raw_pw, safe="")
            auth = f":{pw}@"
        else:
            auth = ""
        return f"{scheme}://{auth}{self.redis_host}:{self.redis_port}/{self.redis_db}"

    def get_redis_connection_params(self) -> dict[str, Any]:
        """Return raw connection parameters suitable for redis.Redis or redis.ConnectionPool."""
        return {
            "host": self.redis_host,
            "port": self.redis_port,
            "db": self.redis_db,
            "password": self.get_secret_value("redis_password"),
            "socket_connect_timeout": self.redis_connect_timeout,
            "socket_timeout": self.redis_socket_timeout,
            "ssl": self.redis_ssl,
        }



@lru_cache
def get_settings() -> Settings:
    """Return the cached singleton Settings instance.

    Loaded once per process lifecycle from environment variables and optional .env file.
    Use reload_settings() or get_settings.cache_clear() when testing overrides.
    """
    return Settings()


def reload_settings(**overrides) -> Settings:
    """Clear settings cache, re-instantiate Settings with optional overrides, and synchronize module exports."""
    get_settings.cache_clear()
    new_settings = Settings(**overrides)

    global _settings, PROJECT_ROOT, ROUTING_CONFIG_PATH, DB_PATH, CLASSIFIER_MODEL_PATH, CLASSIFIER
    global OPENAI_API_KEY, ANTHROPIC_API_KEY, GEMINI_API_KEY, OLLAMA_BASE_URL, PROVIDER_TIMEOUT_SECONDS, ENVIRONMENT, DEBUG, API_HOST, API_PORT, LOG_LEVEL
    global PRICING_CONFIG_PATH, PROVIDER_LEDGER_ENABLED
    global POSTGRES_HOST, POSTGRES_PORT, POSTGRES_DB, POSTGRES_USER, POSTGRES_PASSWORD, POSTGRES_CONNECT_TIMEOUT
    global REDIS_HOST, REDIS_PORT, REDIS_DB, REDIS_PASSWORD, REDIS_CONNECT_TIMEOUT, REDIS_SOCKET_TIMEOUT, REDIS_SSL

    _settings = new_settings
    PROJECT_ROOT = new_settings.project_root
    ROUTING_CONFIG_PATH = new_settings.routing_config_path
    DB_PATH = new_settings.db_path
    CLASSIFIER_MODEL_PATH = new_settings.classifier_model_path
    CLASSIFIER = new_settings.classifier

    OPENAI_API_KEY = new_settings.get_secret_value("openai_api_key")
    ANTHROPIC_API_KEY = new_settings.get_secret_value("anthropic_api_key")
    GEMINI_API_KEY = new_settings.get_secret_value("gemini_api_key")
    OLLAMA_BASE_URL = new_settings.ollama_base_url
    PROVIDER_TIMEOUT_SECONDS = new_settings.provider_timeout_seconds
    PRICING_CONFIG_PATH = new_settings.pricing_config_path
    PROVIDER_LEDGER_ENABLED = new_settings.provider_ledger_enabled

    POSTGRES_HOST = new_settings.postgres_host
    POSTGRES_PORT = new_settings.postgres_port
    POSTGRES_DB = new_settings.postgres_db
    POSTGRES_USER = new_settings.postgres_user
    POSTGRES_PASSWORD = new_settings.get_secret_value("postgres_password")
    POSTGRES_CONNECT_TIMEOUT = new_settings.postgres_connect_timeout

    REDIS_HOST = new_settings.redis_host
    REDIS_PORT = new_settings.redis_port
    REDIS_DB = new_settings.redis_db
    REDIS_PASSWORD = new_settings.get_secret_value("redis_password")
    REDIS_CONNECT_TIMEOUT = new_settings.redis_connect_timeout
    REDIS_SOCKET_TIMEOUT = new_settings.redis_socket_timeout
    REDIS_SSL = new_settings.redis_ssl

    ENVIRONMENT = new_settings.environment
    DEBUG = new_settings.debug
    API_HOST = new_settings.api_host
    API_PORT = new_settings.api_port
    LOG_LEVEL = new_settings.log_level

    return new_settings


# ==============================================================================
# Backward Compatibility Module Exports
# Allows existing consumers (e.g. `settings.DB_PATH`) and test fixtures
# (e.g. `monkeypatch.setattr(settings, "DB_PATH", ...)`) to function without churn.
# ==============================================================================
_settings = get_settings()

PROJECT_ROOT: Path = _settings.project_root
ROUTING_CONFIG_PATH: Path = _settings.routing_config_path
DB_PATH: Path = _settings.db_path
CLASSIFIER_MODEL_PATH: Path = _settings.classifier_model_path
CLASSIFIER: str = _settings.classifier

OPENAI_API_KEY: str | None = _settings.get_secret_value("openai_api_key")
ANTHROPIC_API_KEY: str | None = _settings.get_secret_value("anthropic_api_key")
GEMINI_API_KEY: str | None = _settings.get_secret_value("gemini_api_key")
OLLAMA_BASE_URL: str = _settings.ollama_base_url
PROVIDER_TIMEOUT_SECONDS: float = _settings.provider_timeout_seconds
PRICING_CONFIG_PATH: Path | None = _settings.pricing_config_path
PROVIDER_LEDGER_ENABLED: bool = _settings.provider_ledger_enabled

POSTGRES_HOST: str = _settings.postgres_host
POSTGRES_PORT: int = _settings.postgres_port
POSTGRES_DB: str = _settings.postgres_db
POSTGRES_USER: str = _settings.postgres_user
POSTGRES_PASSWORD: str | None = _settings.get_secret_value("postgres_password")
POSTGRES_CONNECT_TIMEOUT: float = _settings.postgres_connect_timeout

REDIS_HOST: str = _settings.redis_host
REDIS_PORT: int = _settings.redis_port
REDIS_DB: int = _settings.redis_db
REDIS_PASSWORD: str | None = _settings.get_secret_value("redis_password")
REDIS_CONNECT_TIMEOUT: float = _settings.redis_connect_timeout
REDIS_SOCKET_TIMEOUT: float = _settings.redis_socket_timeout
REDIS_SSL: bool = _settings.redis_ssl

ENVIRONMENT: str = _settings.environment
DEBUG: bool = _settings.debug
API_HOST: str = _settings.api_host
API_PORT: int = _settings.api_port
LOG_LEVEL: str = _settings.log_level
