"""Offline Redis command protocol fixture. It does not evaluate Lua."""

from threading import Lock


class SharedCircuitFixture:
    def __init__(self):
        self.now = 0
        self.dropped_reply = False
        self.offline = False
        self.rows = {}
        self.lock = Lock()

    def eval(self, script, keys, name, mode, signature, fresh, threshold, cooldown, ttl, token, trial, signal):
        assert keys == 1 and "redis.call('TIME')" in script and "'PX'" in script
        if self.offline:
            raise TimeoutError("Synthetic Redis failure")
        with self.lock:
            row = self.rows.get(name)
            if row is None:
                row = [signature, fresh, 0, 0, 0]
                if mode != "record":
                    self.rows[name] = row
            sig, epoch, _, reopen, lease = row
            if sig != signature:
                return ["invalid"]
            if mode == "state":
                return ["closed" if not reopen else "open" if self.now < reopen else "half_open"]
            if mode == "acquire":
                if not reopen:
                    return ["closed", epoch]
                if self.now < reopen or self.now < lease:
                    return ["denied"]
                row[1], row[4] = fresh, self.now + ttl
                if self.dropped_reply:
                    self.dropped_reply = False
                    raise TimeoutError("Synthetic missing reply after stored trial")
                return ["half_open", fresh]
            if epoch != token or trial == "1" and self.now >= lease:
                return ["stale"]
            if trial == "1":
                row[1], row[4] = fresh, 0
                row[2], row[3] = (0, 0) if signal == "success" else (threshold, self.now + cooldown)
            elif signal == "success":
                row[2] = 0
            elif signal == "failure":
                row[2] += 1
                if row[2] >= threshold:
                    row[1], row[3] = fresh, self.now + cooldown
            return ["recorded"]
