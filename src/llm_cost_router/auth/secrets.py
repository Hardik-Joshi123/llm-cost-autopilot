"""Bounded operator secret sources and versioned Fernet payload encryption."""

from base64 import urlsafe_b64decode, urlsafe_b64encode
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Annotated, Literal, TYPE_CHECKING

from cryptography.fernet import Fernet, InvalidToken
from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator
from sqlalchemy import func, select
from sqlalchemy.orm import Session

if TYPE_CHECKING:
    from llm_cost_router.settings import Settings

SECRET_FIELDS = (
    "openai_api_key", "anthropic_api_key", "gemini_api_key", "postgres_password",
    "redis_password", "request_idempotency_key", "background_payload_key",
)
Purpose = Literal["replay", "worker"]
_ID = r"^[a-z][a-z0-9_-]{0,23}$"
_PREFIX = b"b23:"


def mounted_secret(root: Path, field: str) -> SecretStr | None:
    approved = root.resolve(strict=True)
    if not approved.is_dir() or field not in SECRET_FIELDS:
        raise ValueError("Invalid mounted secret configuration.")
    path = approved / field
    try:
        target = path.resolve(strict=True)
    except FileNotFoundError:
        if path.is_symlink():
            raise ValueError("Invalid mounted secret link.") from None
        return None
    if not target.is_relative_to(approved) or not target.is_file():
        raise ValueError("Invalid mounted secret path.")
    try:
        with target.open("rb") as handle:
            data = handle.read(8193)
        if len(data) > 8192:
            raise ValueError
        value = data.decode("utf8").removesuffix("\n")
        if data.endswith(b"\r\n"):
            value = value.removesuffix("\r")
        if not value or any(char in value for char in ("\r", "\n", "\x00")):
            raise ValueError
        return SecretStr(value)
    except (ValueError, OSError):
        raise ValueError("Invalid mounted secret content.") from None


def key_bytes(key: SecretStr) -> bytes:
    try:
        encoded = key.get_secret_value().encode("ascii")
        decoded = urlsafe_b64decode(encoded)
        if len(decoded) != 32 or urlsafe_b64encode(decoded) != encoded:
            raise ValueError
        return encoded
    except (ValueError, UnicodeError):
        raise ValueError("Invalid Fernet key configuration.") from None


class Keyring(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)
    version: Literal[1] = 1
    purpose: Purpose
    active: Annotated[str, Field(pattern=_ID)]
    keys: Annotated[dict[str, SecretStr], Field(min_length=1, max_length=8)]
    accept_legacy: bool = True

    @model_validator(mode="after")
    def validate_ring(self):
        if self.active not in self.keys or any(not re.fullmatch(_ID, k) or k == "legacy" for k in self.keys):
            raise ValueError("Invalid active or previous key identifiers.")
        if len({key_bytes(key) for key in self.keys.values()}) != len(self.keys):
            raise ValueError("Key identifiers require distinct key material.")
        return self


class KeyVersionUnavailable(InvalidToken):
    """An envelope names a key unavailable in this process."""


class PayloadEncryption:
    def __init__(self, purpose: Purpose, *, legacy: SecretStr | None, ring: Keyring | None = None):
        if ring is not None and ring.purpose != purpose:
            raise ValueError("Unexpected encryption purpose.")
        self._purpose = purpose.encode("ascii")
        self.active = ring.active if ring else "legacy"
        self._keys = {name: Fernet(key_bytes(key)) for name, key in ring.keys.items()} if ring else {}
        if legacy is not None and (ring is None or ring.accept_legacy):
            self._keys["legacy"] = Fernet(key_bytes(legacy))
        if self.active not in self._keys:
            raise ValueError("Active encryption key is unavailable.")

    @property
    def key_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._keys))

    def encrypt(self, data: bytes) -> bytes:
        cipher = self._keys[self.active]
        if self.active == "legacy":
            return cipher.encrypt(data)
        header = _PREFIX + self._purpose + b":" + self.active.encode("ascii") + b":"
        return header + cipher.encrypt(header + data)

    def decrypt(self, data: bytes) -> bytes:
        if not data.startswith(_PREFIX):
            legacy = self._keys.get("legacy")
            if legacy is None:
                raise KeyVersionUnavailable
            return legacy.decrypt(data)
        parts = data.split(b":", 3)
        if len(parts) != 4 or parts[1] != self._purpose or not 1 <= len(parts[2]) <= 24:
            raise InvalidToken
        try:
            identity = parts[2].decode("ascii")
        except UnicodeError:
            raise InvalidToken from None
        if identity == "legacy" or not re.fullmatch(_ID, identity):
            raise InvalidToken
        cipher = self._keys.get(identity)
        if cipher is None:
            raise KeyVersionUnavailable
        header = b":".join(parts[:3]) + b":"
        raw = cipher.decrypt(parts[3])
        if not raw.startswith(header):
            raise InvalidToken
        return raw[len(header):]


def load_keyring(path: Path | None) -> Keyring | None:
    if path is None:
        return None
    try:
        with path.open("rb") as handle:
            raw = handle.read(16385)
        if len(raw) > 16384:
            raise ValueError
        return Keyring.model_validate_json(raw)
    except (ValueError, OSError):
        raise ValueError("Encryption keyring configuration is unavailable.") from None


@dataclass(frozen=True)
class EncryptionSettings:
    replay: PayloadEncryption | None
    worker: PayloadEncryption | None

    @classmethod
    def load(cls, cfg: "Settings") -> "EncryptionSettings":
        replay = load_keyring(cfg.replay_keyring_file)
        worker = load_keyring(cfg.background_keyring_file)
        materials = [key_bytes(key) for key in (cfg.request_idempotency_key, cfg.background_payload_key) if key is not None]
        for ring in (replay, worker):
            if ring:
                materials.extend(key_bytes(key) for key in ring.keys.values())
        if len(set(materials)) != len(materials):
            raise ValueError("Encryption and indexing purposes require distinct keys.")
        if cfg.request_idempotency_mode != "off" and cfg.request_idempotency_key is None:
            raise ValueError("Replay indexing requires its configured stable key.")
        return cls(
            PayloadEncryption("replay", legacy=cfg.request_idempotency_key, ring=replay)
            if replay is not None or cfg.request_idempotency_key is not None else None,
            PayloadEncryption("worker", legacy=cfg.background_payload_key, ring=worker)
            if worker is not None or cfg.background_payload_key is not None else None,
        )


def check_retained(session: Session, purpose: Purpose, proposed: PayloadEncryption, *, limit: int = 10000,
                   versioned_only: bool = False) -> int:
    """Verify a proposed ring with writers stopped, including legacy ciphertext."""
    from llm_cost_router.database.background_models import BackgroundJob
    from llm_cost_router.database.idempotency_models import RequestReplay

    if not 1 <= limit <= 10000:
        raise ValueError("Invalid key dependency inspection limit.")
    column = RequestReplay.ciphertext if purpose == "replay" else BackgroundJob.payload
    statement = select(column).where(column.is_not(None)).limit(limit + 1).execution_options(yield_per=32)
    if versioned_only:
        statement = statement.where(func.substr(column, 1, len(_PREFIX)) == _PREFIX)
    count = 0
    for ciphertext in session.scalars(statement):
        count += 1
        if count > limit or ciphertext is None:
            raise ValueError("Key dependency inspection exceeded its bound.")
        try:
            proposed.decrypt(ciphertext)
        except InvalidToken:
            raise ValueError("A retained encrypted record requires a compatible key.") from None
    return count
