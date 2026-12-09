"""Operator-only process configuration. The default opens no telemetry connections."""

from ipaddress import ip_address
from pathlib import Path
from typing import Literal, Self
from urllib.parse import urlsplit

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class TelemetryConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="AUTOPILOT_TELEMETRY_", hide_input_in_errors=True)
    tracing: Literal["off", "local", "otlp"] = "off"
    metrics: bool = False
    environment: Literal["development", "test", "staging", "production"] = "development"
    sample_ratio: float = Field(default=0.1, ge=0, le=1, allow_inf_nan=False)
    endpoint: str | None = Field(default=None, repr=False, max_length=512)
    allow_local_http: bool = False
    exporter_token: SecretStr | None = None
    metrics_token: SecretStr | None = None
    exporter_ca_file: Path | None = Field(default=None, repr=False)
    metrics_token_file: Path | None = Field(default=None, repr=False)
    export_timeout: float = Field(default=2, gt=0, le=5)
    shutdown_timeout: float = Field(default=3, gt=0, le=10)
    queue_size: int = Field(default=512, ge=32, le=4096)
    worker_metrics_port: int | None = Field(default=None, ge=1024, le=65535)
    worker_metrics_host: str = "127.0.0.1"

    @model_validator(mode="after")
    def validate_boundaries(self) -> Self:
        if self.metrics_token_file is not None:
            if self.metrics_token is not None:
                raise ValueError("Configure exactly one metrics credential source.")
            try:
                with self.metrics_token_file.open("rb") as handle:
                    data = handle.read(260)
                self.metrics_token = SecretStr(data.decode("ascii").removesuffix("\n").removesuffix("\r"))
            except (OSError, ValueError):
                raise ValueError("The operator metrics credential is unavailable.") from None
        if self.metrics and (not self.metrics_token or not _token(self.metrics_token, minimum=32)
                             or self.metrics_token.get_secret_value().startswith("llm22_")):
            raise ValueError("Metrics require a separate printable operator token of at least 32 characters.")
        if self.worker_metrics_port and not self.metrics:
            raise ValueError("A worker scrape port requires explicit metrics enablement.")
        if self.worker_metrics_host != "127.0.0.1":
            try:
                host = ip_address(self.worker_metrics_host)
                if (host.version != 4 or not host.is_private or host.is_unspecified or host.is_multicast
                        or host.is_link_local or host.is_reserved or not self.worker_metrics_port):
                    raise ValueError
            except ValueError:
                raise ValueError("Worker metrics require a specific private IPv4 listen address and port.") from None
        if self.exporter_token and not _token(self.exporter_token, minimum=1):
            raise ValueError("Invalid exporter credential.")
        if self.metrics_token and self.exporter_token and self.metrics_token == self.exporter_token:
            raise ValueError("Use separate scrape and exporter credentials.")
        if self.tracing != "otlp":
            return self
        try:
            endpoint = urlsplit(self.endpoint or "")
            hostname = endpoint.hostname
            if not hostname or endpoint.username is not None or endpoint.password is not None or endpoint.query or endpoint.fragment:
                raise ValueError
            if endpoint.path != "/v1/traces" or endpoint.port == 0 or any(c.isspace() for c in (self.endpoint or "")):
                raise ValueError
            if endpoint.scheme == "http":
                if (not self.allow_local_http or self.environment not in ("test", "development")
                        or self.exporter_token or self.exporter_ca_file or not ip_address(hostname).is_loopback):
                    raise ValueError
            elif endpoint.scheme != "https":
                raise ValueError
        except ValueError:
            raise ValueError("Use an operator HTTPS OTLP /v1/traces endpoint or explicit unauthenticated loopback development HTTP.") from None
        return self


def _token(value: SecretStr, *, minimum: int) -> bool:
    token = value.get_secret_value()
    return minimum <= len(token) <= 256 and all(33 <= ord(char) <= 126 for char in token)
