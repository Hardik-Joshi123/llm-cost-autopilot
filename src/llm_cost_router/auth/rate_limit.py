"""Shared ingress token buckets with one Redis admission transaction."""

from hashlib import sha256
from ipaddress import ip_address
from pathlib import Path
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator
from redis.exceptions import RedisError

from llm_cost_router.auth.identity import RequestPrincipal
from llm_cost_router.core.exceptions import ApplicationError
from llm_cost_router.observability.telemetry import observed

Dimension = Literal["ingress", "organization", "project", "principal", "credential", "route"]
Route = Literal["inference", "read", "feedback"]
_LABEL = r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,39}$"


class Quota(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    dimension: Dimension
    per_minute: Annotated[int, Field(ge=1, le=60000)]
    burst: Annotated[int, Field(ge=1, le=10000)]


class ProjectBurst(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    project: UUID
    burst: Annotated[int, Field(ge=1, le=10000)]


class RatePolicy(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    version: Literal[1] = 1
    namespace: Annotated[str, Field(pattern=_LABEL)]
    revision: Annotated[int, Field(ge=1, le=1_000_000)]
    ttl_seconds: Annotated[int, Field(ge=60, le=604800)] = 3600
    inference_cost: Annotated[int, Field(ge=1, le=100)] = 1
    read_cost: Annotated[int, Field(ge=1, le=100)] = 1
    feedback_cost: Annotated[int, Field(ge=1, le=100)] = 1
    quotas: Annotated[tuple[Quota, ...], Field(min_length=2, max_length=6)]
    project_bursts: Annotated[tuple[ProjectBurst, ...], Field(max_length=128)] = ()

    @model_validator(mode="after")
    def validate_quotas(self):
        dimensions = {quota.dimension for quota in self.quotas}
        if len(dimensions) != len(self.quotas) or not {"ingress", "organization"} <= dimensions:
            raise ValueError("Exactly one ingress and organization quota are required.")
        for quota in self.quotas:
            minimum_burst = 1 if quota.dimension == "ingress" else max(
                self.inference_cost, self.read_cost, self.feedback_cost,
            )
            if quota.burst < minimum_burst or self.ttl_seconds * quota.per_minute < quota.burst * 60:
                raise ValueError("Quota cost or expiration is incompatible with the burst.")
        project_quota = next((q for q in self.quotas if q.dimension == "project"), None)
        if self.project_bursts and (project_quota is None or len({p.project for p in self.project_bursts}) != len(self.project_bursts)):
            raise ValueError("Project overrides require a unique configured project quota.")
        if project_quota and any(
            p.burst < max(self.inference_cost, self.read_cost, self.feedback_cost)
            or self.ttl_seconds * project_quota.per_minute < p.burst * 60 for p in self.project_bursts
        ):
            raise ValueError("Invalid project burst override.")
        return self

    @property
    def fingerprint(self) -> str:
        canonical = self.model_copy(update={
            "quotas": tuple(sorted(self.quotas, key=lambda q: q.dimension)),
            "project_bursts": tuple(sorted(self.project_bursts, key=lambda p: p.project)),
        })
        return sha256(canonical.model_dump_json().encode()).hexdigest()


def load_policy(path: Path) -> RatePolicy:
    with path.open("rb") as handle:
        raw = handle.read(16385)
    if len(raw) > 16384:
        raise ValueError("Rate policy exceeds the configuration limit.")
    return RatePolicy.model_validate_json(raw)


class TooManyRequests(ApplicationError):
    http_status = 429
    error_code = "PLATFORM_RATE_LIMITED"
    title = "Too Many Requests"
    default_client_detail = "The platform request quota is exhausted."

    def __init__(self, retry_after: int):
        super().__init__("Platform request quota exhausted.")
        self.retry_after = retry_after


class RateLimitUnavailable(ApplicationError):
    http_status = 503
    error_code = "RATE_LIMIT_UNAVAILABLE"
    title = "Rate Limit Unavailable"
    default_client_detail = "Platform request admission is unavailable."

    def __init__(self):
        super().__init__("Shared quota unavailable.")


# One request unit = 60,000 fixed-point units. RPM is the refill per millisecond.
# Read every bucket, compute the complete decision, and only then write.
SCRIPT = """
local stamp = redis.call('TIME')
local now = stamp[1]*1000 + math.floor(stamp[2]/1000)
local signature = ARGV[1]
local ttl = tonumber(ARGV[2])
local retry, entries = 0, {}
for i, key in ipairs(KEYS) do
    local capacity = tonumber(ARGV[3*i])*60000
    local refill = tonumber(ARGV[3*i+1])
    local cost = tonumber(ARGV[3*i+2])*60000
    local balance, at = capacity, now
    local raw = redis.call('GET', key)
    if raw then
        local saved = cjson.decode(raw)
        if saved[1] ~= signature or type(saved[2]) ~= 'number'
           or type(saved[3]) ~= 'number' or saved[2] < 0 or saved[2] > capacity
           or saved[2] % 1 ~= 0 or saved[3] < 0 or saved[3] % 1 ~= 0
           or saved[3] - now > ttl*1000 then
            return {-1}
        end
        at = math.max(saved[3], now)
        balance = math.min(capacity, saved[2] + math.min(now-saved[3] > 0 and now-saved[3] or 0, ttl*1000)*refill)
    end
    if balance < cost then
        retry = math.max(retry, math.ceil((math.ceil((cost-balance)/refill) + at - now)/1000))
    else
        entries[#entries+1] = key
        entries[#entries+1] = cjson.encode({signature,balance-cost,at})
    end
end
if retry > 0 then return {0,retry} end
for _, key in ipairs(KEYS) do
    if not redis.acl_check_cmd('EXPIRE',key,ttl) then return {-1} end
end
redis.call('MSET', unpack(entries))
for _, key in ipairs(KEYS) do redis.call('EXPIRE',key,ttl) end
return {1}
"""


class RedisQuota:
    def __init__(self, policy: RatePolicy, client):
        self.policy, self.client = policy, client
        self.signature = policy.fingerprint
        self.project_bursts = {p.project.hex: p.burst for p in policy.project_bursts}

    def ingress(self, peer: tuple[str, int] | None) -> None:
        # Fixed cardinality and a process-independent global ingress ceiling.
        try:
            address = ip_address(peer[0]).packed if peer else b""
        except ValueError:
            address = b""
        shard = int.from_bytes(sha256(address).digest()[:2], "big") % 256
        self._admit({"ingress": (f"peer-{shard}",)}, 1, global_ingress=True)

    def authenticated(self, actor: RequestPrincipal, route: Route) -> None:
        org = actor.organization.hex
        dimensions: dict[Dimension, tuple[str, ...]] = {
            "organization": (org,),
            "principal": (org, actor.principal.hex),
            "credential": (org, actor.credential.hex),
            "route": (org, route),
        }
        if actor.project is not None:
            dimensions["project"] = (org, actor.project.hex)
        self._admit(dimensions, getattr(self.policy, f"{route}_cost"))

    @observed("quota.redis")
    def _admit(self, identities: dict[Dimension, tuple[str, ...]], cost: int, *, global_ingress=False) -> None:
        keys: list[str] = []
        settings: list[int] = []
        for quota in self.policy.quotas:
            identity = identities.get(quota.dimension)
            if identity is None:
                continue
            scopes = (identity, ("global",)) if global_ingress else (identity,)
            for scope in scopes:
                key = ":".join((self.policy.namespace, quota.dimension, *scope))
                keys.append(f"llm-cost:quota:v1:{key}")
                burst = self.project_bursts.get(scope[-1], quota.burst) if quota.dimension == "project" else quota.burst
                settings.extend((burst, quota.per_minute, cost))
        try:
            reply = self.client.eval(SCRIPT, len(keys), *keys, self.signature, self.policy.ttl_seconds, *settings)
            if reply == [1]:
                return
            if (isinstance(reply, list) and len(reply) == 2 and reply[0] == 0
                    and type(reply[1]) is int and 1 <= reply[1] <= 2*self.policy.ttl_seconds):
                raise TooManyRequests(reply[1])
        except (RedisError, ValueError, OSError):
            raise RateLimitUnavailable() from None
        raise RateLimitUnavailable()
