"""Atomic shared admission. Redis TIME and epochs fence competing trials."""

from hashlib import sha256
import json
from uuid import UUID, uuid4

from redis.exceptions import RedisError

from llm_cost_router.core.exceptions import CircuitOpenError, ReliabilityStateUnavailable
from llm_cost_router.reliability.circuit import CircuitState, Deployment, Permit, Signal
from llm_cost_router.reliability.policy import CircuitPolicy

# One key and one EVAL per operation. No operation retries on an ambiguous reply.
SCRIPT = """
local key = KEYS[1]
local mode, signature, new_epoch = ARGV[1], ARGV[2], ARGV[3]
local threshold, cooldown, trial_ms = tonumber(ARGV[4]), tonumber(ARGV[5]), tonumber(ARGV[6])
local epoch, trial, signal = ARGV[7], ARGV[8] == '1', ARGV[9]
local time = redis.call('TIME')
local now = tonumber(time[1])*1000 + math.floor(tonumber(time[2])/1000)
local raw = redis.call('GET', key)
local r = {sig=signature, epoch=new_epoch, failures=0, until_ms=0, trial_until=0}
if raw then
    r = cjson.decode(raw)
    if r.sig ~= signature or type(r.epoch) ~= 'string' or type(r.failures) ~= 'number'
       or type(r.until_ms) ~= 'number' or type(r.trial_until) ~= 'number' then
        return {'invalid'}
    end
end
local function save()
    redis.call('SET', key, cjson.encode(r), 'PX', math.max(7200000, cooldown + trial_ms + 1000))
end
if mode == 'state' then
    if r.until_ms == 0 then return {'closed'} end
    if now < r.until_ms then return {'open'} end
    return {'half_open'}
end
if mode == 'acquire' then
    if r.until_ms == 0 then save(); return {'closed', r.epoch} end
    if now < r.until_ms or now < r.trial_until then return {'denied'} end
    r.epoch = new_epoch
    r.trial_until = now + trial_ms
    save()
    return {'half_open', r.epoch}
end
if not raw or r.epoch ~= epoch then return {'stale'} end
if trial then
    if r.trial_until == 0 or now >= r.trial_until then return {'stale'} end
    r.epoch = new_epoch
    r.trial_until = 0
    if signal == 'success' then
        r.failures = 0; r.until_ms = 0
    else
        r.failures = threshold; r.until_ms = now + cooldown
    end
elseif r.until_ms == 0 then
    if signal == 'success' then r.failures = 0 end
    if signal == 'failure' then
        r.failures = r.failures + 1
        if r.failures >= threshold then
            r.epoch = new_epoch; r.until_ms = now + cooldown; r.trial_until = 0
        end
    end
end
save()
return {'recorded'}
"""


class RedisCircuit:
    def __init__(self, policy: CircuitPolicy, client=None):
        if client is None:
            from llm_cost_router.cache.redis import get_redis_client
            client = get_redis_client()
        self.policy, self.client = policy, client
        self.signature = sha256(policy.model_dump_json().encode()).hexdigest()

    def _call(self, mode: str, key: Deployment, permit: Permit | None = None, signal: str = "") -> tuple[str, ...]:
        digest = sha256(json.dumps(key, separators=(",", ":")).encode()).hexdigest()
        name = f"llm-cost:circuit:v1:{self.policy.namespace}:{digest}"
        try:
            reply = self.client.eval(SCRIPT, 1, name, mode, self.signature, uuid4().hex, self.policy.failure_threshold,
                                     max(1, int(self.policy.cooldown_seconds * 1000)), int(self.policy.trial_seconds * 1000),
                                     permit.epoch.hex if permit else "", "1" if permit and permit.trial else "0", signal)
            if not isinstance(reply, (list, tuple)) or not reply:
                raise ValueError
            values = tuple(item.decode("ascii") if isinstance(item, bytes) else str(item) for item in reply)
            if values[0] not in ("closed", "open", "half_open", "denied", "stale", "recorded"):
                raise ValueError
            return values
        except (RedisError, ValueError, OSError, TimeoutError):
            raise ReliabilityStateUnavailable("Shared circuit coordination is unavailable.") from None

    def acquire(self, key: Deployment) -> Permit | None:
        if not self.policy.enabled:
            return None
        result = self._call("acquire", key)
        if result[0] == "denied":
            raise CircuitOpenError("The shared circuit denies this deployment.")
        try:
            if len(result) == 2 and result[0] in ("closed", "half_open"):
                return Permit(key, UUID(result[1]), result[0] == "half_open")
        except ValueError:
            pass
        raise ReliabilityStateUnavailable("Invalid shared circuit admission result.")

    def record(self, permit: Permit | None, signal: Signal) -> None:
        if permit is not None:
            self._call("record", permit.key, permit, signal)

    def state(self, key: Deployment) -> CircuitState:
        if not self.policy.enabled:
            return "disabled"
        state = self._call("state", key)[0]
        if state in ("closed", "open", "half_open"):
            return state
        raise ReliabilityStateUnavailable("Invalid shared circuit status.")
