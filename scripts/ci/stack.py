"""Validate and exercise unique disposable B26 Compose projects on a hosted Linux runner."""

import argparse
from collections import Counter
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from hashlib import sha256
from ipaddress import ip_address
import json
import os
from pathlib import Path
from secrets import token_hex
import ssl
import subprocess
import sys
import tempfile
from time import monotonic, sleep
from uuid import uuid4

import httpx

from scripts.ci.check import SECRET

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "docker-compose.prod.yml"
OVERLAYS = ROOT / "deploy/docker"
CI = ROOT / "deploy/ci/compose.integration.yml"
MATH_PROMPT = "Calculate 2 + 2."


def dump(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def prepare(directory: Path) -> None:
    from cryptography import x509
    from cryptography.fernet import Fernet
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from llm_cost_router.benchmarking.runner import _fixtures_for

    directory.chmod(0o700)
    secrets, policy = directory / "secrets", directory / "policy"
    secrets.mkdir(mode=0o700)
    policy.mkdir(mode=0o755)

    def secret(name: str, contents: bytes) -> None:
        path = secrets / name
        path.write_bytes(contents)
        # The outer directory is private on the runner. The Compose bind mount
        # must be readable by the service UID inside its isolated container.
        path.chmod(0o644)

    for name in ("postgres_super_password", "postgres_migration_password", "postgres_runtime_password", "redis_password",
                 "gateway_metrics_token", "worker_metrics_token", "grafana_admin_password"):
        secret(name, token_hex(32).encode() + b"\n")
    secret("openai_api_key", ("b27-ci-" + token_hex(32)).encode())
    secret("request_idempotency_key", Fernet.generate_key())
    for name, purpose in (("replay_keyring", "replay"), ("background_keyring", "worker")):
        secret(name, json.dumps({"version": 1, "purpose": purpose, "active": "ci",
                                 "keys": {"ci": Fernet.generate_key().decode()}, "accept_legacy": False}).encode())

    now = datetime.now(UTC)
    ca_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    ca_name = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, "B27 disposable CA")])

    def cert(name, key, sans=()):
        subject = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, name)])
        builder = (x509.CertificateBuilder().subject_name(subject).issuer_name(ca_name).public_key(key.public_key())
                   .serial_number(x509.random_serial_number()).not_valid_before(now - timedelta(minutes=5))
                   .not_valid_after(now + timedelta(hours=4)).add_extension(x509.BasicConstraints(ca=not sans, path_length=None),
                                                                          critical=True))
        if sans:
            builder = builder.add_extension(x509.SubjectAlternativeName(sans), critical=False)
        return builder.sign(ca_key, hashes.SHA256()).public_bytes(serialization.Encoding.PEM)

    secret("collector_ca", cert("B27 disposable CA", ca_key))
    for name, host, filename in (("site", "autopilot-ci.test", "site_certificate"),
                                 ("collector", "otel-collector", "collector_certificate")):
        key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        sans = [x509.DNSName(host)]
        if name == "site":
            sans.append(x509.IPAddress(ip_address("127.0.0.1")))
        secret(filename, cert(host, key, sans))
        secret(f"{name}_key", key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                               serialization.NoEncryption()))

    quota = json.loads((ROOT / "config/rate-limit.example.json").read_bytes())
    quota["namespace"] = "b27-ci"
    dump(policy / "rate-limit.json", quota)
    verification = json.loads((ROOT / "config/selective-verification.example.json").read_bytes())
    verification.update(optional_categories=[], reference_categories=["mathematics"])
    dump(policy / "verification.json", verification)
    reliability = json.loads((ROOT / "config/provider-reliability.shared.example.json").read_bytes())
    reliability["circuit"]["namespace"] = "b27-ci"
    dump(policy / "reliability.json", reliability)
    (policy / "routing.yaml").write_text("routing: {tier_1: gpt-4o-mini, tier_2: gpt-4o-mini, tier_3: gpt-4o-mini}\n",
                                         encoding="ascii")
    dump(policy / "pricing.json", _fixtures_for({"gpt-4o-mini", "gpt-4o"}).model_dump(mode="json"))
    values = {"AUTOPILOT_SECRET_DIR": secrets, "AUTOPILOT_POLICY_DIR": policy, "AUTOPILOT_TLS_DIR": secrets,
              "AUTOPILOT_MONITORING_DIR": secrets, "AUTOPILOT_PUBLIC_HOST": "autopilot-ci.test",
              "AUTOPILOT_PUBLIC_BIND": "127.0.0.1", "AUTOPILOT_GRAFANA_PORT": "43000",
              "AUTOPILOT_IMAGE_TAG": "b27-check"}
    (directory / "compose.env").write_text("".join(f"{name}='{value.as_posix() if isinstance(value, Path) else value}'\n"
                                                   for name, value in values.items()), encoding="utf-8")


class Stack:
    def __init__(self, directory: Path, prefix: list[str], project: str) -> None:
        self.directory = directory
        self.base = [*prefix, "--env-file", str(directory / "compose.env"), "-p", project, "-f", str(BASE)]
        self.https = ["-f", str(OVERLAYS / "compose.https.yml")]
        self.monitor = ["-f", str(OVERLAYS / "compose.monitoring.yml"), "--profile", "monitoring"]
        self.fixture = ["-f", str(CI)]
        self.live = [*self.https, *self.monitor, *self.fixture]
        self.environment = {name: value for name, value in os.environ.items()
                            if not name.upper().startswith(("AUTOPILOT_", "COMPOSE_"))
                            and name.upper() not in {"DOCKER_HOST", "DOCKER_CONTEXT", "DOCKER_CERT_PATH", "DOCKER_TLS_VERIFY"}}

    def call(self, phase: str, args: list[str], *, overlays=None, data=None, timeout=45, include_stderr=False) -> bytes:
        command = [*self.base, *(self.live if overlays is None else overlays), *args]
        result = subprocess.run(command, cwd=ROOT, env=self.environment, input=data, capture_output=True, timeout=timeout)
        if result.returncode:
            raise RuntimeError(f"{phase} returned exit {result.returncode}.")
        return result.stdout + (result.stderr if include_stderr else b"")

    def exec(self, role: str, args: list[str], **kwargs) -> bytes:
        return self.call(f"{role} check", ["exec", "-T", role, *args], **kwargs)

    def fixture_call(self, action: str, *args, data=None, restore=False):
        env = ["-e", "POSTGRES_HOST=postgres-restore"] if restore else []
        output = self.call(action, ["exec", "-T", *env, "api", "python", "/ci/live_fixture.py", action, *args], data=data)
        return json.loads(output.splitlines()[-1])

    def validation(self) -> dict:
        variants = {"core": [], "https": self.https, "monitoring": self.monitor, "combined": self.https + self.monitor,
                    "provider": ["-f", str(OVERLAYS / "compose.providers.example.yml")], "ci": self.live,
                    "restore": [*self.live, "--profile", "restore"]}
        results = {}
        for name, overlays in variants.items():
            start = monotonic()
            self.call(f"{name} validation", ["config", "--quiet"], overlays=overlays)
            config = json.loads(self.call(name, ["config", "--format", "json"], overlays=overlays))
            services = config["services"]
            assert not ({"postgres", "redis", "api", "worker", "prometheus", "otel-collector"} & {
                role for role, val in services.items() if val.get("ports")})
            assert config["networks"]["data"]["internal"] and config["networks"]["edge"]["internal"]
            assert services["api"]["depends_on"]["migrate"]["condition"] == "service_completed_successfully"
            assert services["api"]["environment"]["BUDGET_MODE"] == "guarded"
            assert services["api"]["environment"]["REQUEST_IDEMPOTENCY_MODE"] == "trusted_scope"
            assert services["api"]["image"] == services["worker"]["image"] == services["migrate"]["image"]
            assert all(services[x].get("mem_limit") for x in ("api", "worker", "postgres", "redis", "web"))
            if name in {"ci", "restore"}:
                assert config["networks"]["provider_egress"]["internal"]
                assert all(port["host_ip"] == "127.0.0.1" for svc in services.values() for port in svc.get("ports", []))
                assert services["api"]["command"] == ["python", "/ci/live_fixture.py", "api"]
                assert services["worker"]["command"] == ["python", "/ci/live_fixture.py", "worker"]
            if name == "restore":
                assert any(volume["source"] == "postgres_restore_data" for volume in services["postgres-restore"]["volumes"])
            results[name] = {"exit": 0, "seconds": round(monotonic() - start, 3), "services": sorted(services)}
        return results


def eventually(check, seconds=60):
    end = monotonic() + seconds
    while True:
        result = check()
        if result:
            return result
        if monotonic() >= end:
            raise AssertionError("Bounded readiness or evidence poll expired.")
        sleep(1)


def monitor(stack: Stack, counts: dict, tenant_key: str) -> dict:
    # Query inside the existing scrape network. Prometheus is never published on a host port.
    def internal(url: str):
        output = stack.exec("api", ["python", "-c",
                                   "import sys,urllib.request; print(urllib.request.urlopen(sys.argv[1],timeout=4).read().decode())",
                                   url])
        return json.loads(output)

    def query(expression: str):
        from urllib.parse import urlencode
        return internal("http://prometheus:9090/api/v1/query?" + urlencode({"query": expression}))["data"]["result"]

    def healthy():
        try:
            targets = internal("http://prometheus:9090/api/v1/targets")["data"]["activeTargets"]
            return len(targets) == 2 and all(target["health"] == "up" for target in targets)
        except RuntimeError:
            return False

    eventually(healthy)
    measured = eventually(lambda: {row["metric"]["purpose"]: int(float(row["value"][1]))
                                   for row in query("sum by (purpose) (llm_autopilot_provider_dispatches_total)")} == counts)
    groups = internal("http://prometheus:9090/api/v1/rules")["data"]["groups"]
    assert sum(len(group["rules"]) for group in groups) == 6
    logs = eventually(lambda: (log if b"spans" in log.lower() and b"traces" in log.lower() else b"")
                      if (log := stack.call("collector reception", ["logs", "--no-color", "otel-collector"],
                                            include_stderr=True)) else b"")
    assert not SECRET.search(logs) and ANSWER_MARKER not in logs
    for role, url in (("api", "http://127.0.0.1:8000/metrics"), ("worker", "http://172.31.242.20:9464/metrics")):
        stack.exec(role, ["python", "-c",
                          "import httpx,sys; k=sys.stdin.read(); "
                          "assert httpx.get(sys.argv[1],timeout=4).status_code == 404; "
                          "assert httpx.get(sys.argv[1],headers={'Authorization':'Bearer '+k},timeout=4).status_code == 404",
                          url], data=tenant_key.encode())
    password = (stack.directory / "secrets/grafana_admin_password").read_text().strip()
    with httpx.Client(base_url="http://127.0.0.1:43000", trust_env=False, timeout=5) as grafana:
        eventually(lambda: grafana.get("/api/health").is_success)
        assert grafana.get("/api/search").status_code in {401, 403}
        auth = ("admin", password)
        dashboards = eventually(lambda: (items if len(items) == 5 else None)
                                if isinstance(items := grafana.get("/api/search", auth=auth).json(), list) else None)
        panels = sum(len(grafana.get("/api/dashboards/uid/" + item["uid"], auth=auth).json()["dashboard"]["panels"])
                     for item in dashboards)
        assert panels == 29
        panel = grafana.get("/api/datasources/proxy/uid/autopilot-prometheus/api/v1/query", auth=auth,
                            params={"query": "sum(llm_autopilot_provider_dispatches_total)"})
        assert panel.status_code == 200 and float(panel.json()["data"]["result"][0]["value"][1]) == sum(counts.values())
    return {"collector_received": True, "scrapes": 2, "rules": 6, "dashboards": 5, "panels": panels,
            "promql_matches": measured, "sdk_counts": counts}


ANSWER_MARKER = b"B27 controlled answer."


def exercise(stack: Stack, evidence: Path) -> None:
    def stage(name, value):
        outcomes[name] = value
        dump(evidence / "live.json", outcomes)

    outcomes = {}
    stack.call("data ready", ["up", "-d", "--wait", "--wait-timeout", "90", "postgres", "redis"], timeout=120)
    stack.call("migration", ["up", "--no-deps", "--no-build", "--exit-code-from", "migrate", "migrate"], timeout=90)
    stack.call("API ready", ["up", "-d", "--no-deps", "--no-build", "--wait", "--wait-timeout", "90", "api"], timeout=120)
    stack.call("Worker, HTTPS and monitoring ready",
               ["up", "-d", "--no-deps", "--no-build", "--wait", "--wait-timeout", "150", "worker", "web",
                "otel-collector", "prometheus", "grafana"], timeout=180)
    stage("startup", {"postgres_redis": True, "one_shot_migrate": True, "independent_worker": True})
    keys = stack.fixture_call("seed")
    stage("redis", stack.fixture_call("coordination", data=json.dumps(keys).encode()))

    def headers(who, key=None):
        pair = keys[who]
        result = {"authorization": "Bearer " + pair["key"], "x-project-id": pair["project"]}
        if key:
            result["idempotency-key"] = key
        return result

    ssl_context = ssl.create_default_context(cafile=str(stack.directory / "secrets/collector_ca"))
    with httpx.Client(trust_env=False, timeout=15) as plain:
        redirect = plain.get("http://127.0.0.1/")
        assert redirect.status_code in {301, 308} and redirect.headers["location"] == "https://autopilot-ci.test/"
        assert "strict-transport-security" not in redirect.headers
    with httpx.Client(base_url="https://127.0.0.1", trust_env=False, verify=ssl_context, timeout=20) as web:
        index = web.get("/cost")
        assert index.status_code == 200 and "strict-transport-security" in index.headers
        assert "content-security-policy" in index.headers
        import re
        asset = re.search(r'src="(/assets/[^"]+)"', index.text)
        assert asset and web.get(asset[1]).is_success
        assert web.get("/metrics", headers=headers("alpha")).status_code == 404
        assert web.get("/__fixture/ready").status_code == 404
        assert web.get("/v1/models").status_code in {401, 403, 404}
        buckets = stack.fixture_call("ingress")
        for value in ("192.0.2.1", "192.0.2.44"):
            supplied = [*headers("alpha").items(), ("Forwarded", "for=" + value), ("X-Forwarded-For", value),
                        ("X-Autopilot-Client", value), ("X-Autopilot-Client", "malformed")]
            assert web.get("/v1/models", headers=supplied).status_code == 200
        assert stack.fixture_call("ingress") == buckets == 1

        body = {"prompt": MATH_PROMPT, "max_tokens": 20}
        idem = "b27-shared-replay-key"
        request_id, trace_id = uuid4().hex, uuid4().hex
        first = web.post("/v1/completions", json=body,
                         headers={**headers("alpha", idem), "x-request-id": request_id, "x-trace-id": trace_id})
        assert first.status_code == 200
        assert first.headers["x-request-id"] == request_id and first.headers["x-trace-id"] == trace_id
        identity = first.headers["x-accounting-id"]

        def terminal():
            state = stack.fixture_call("snapshot", identity)
            return state if state["job"] and state["job"]["state"] == "completed" else None

        before = eventually(terminal, 75)
        assert before["organization"] == keys["alpha"]["organization"] and before["project"] == keys["alpha"]["project"]
        assert before["job"]["claimed"] and before["replay"]
        assert Counter(row[1] for row in before["attempts"]) == {"original": 1, "reference": 1, "judge": 1}
        assert all(row[2] == "completed" for row in before["attempts"])
        assert before["reserved_states"] == ["settled"] * 3
        assert Decimal(before["settled_usd"]) == Decimal("0.00036") == Decimal(before["aggregate"]["total"])
        assert stack.fixture_call("invocations") == {"original": 1, "reference": 1, "judge": 1}
        assert web.get(f"/v1/requests/{identity}", headers=headers("alpha")).status_code == 200
        for who in ("foreign", "sibling"):
            assert web.get(f"/v1/requests/{identity}", headers=headers(who)).status_code in {403, 404}
        denied = web.post("/v1/completions", json=body, headers=headers("empty"))
        assert denied.status_code == 409 and denied.json()["error_code"] == "BUDGET_CAPACITY_UNAVAILABLE"
        assert stack.fixture_call("invocations") == {"original": 1, "reference": 1, "judge": 1}

        other = web.post("/v1/completions", json=body, headers=headers("foreign", idem))
        assert other.status_code == 200 and other.headers["x-accounting-id"] != identity
        other_identity = other.headers["x-accounting-id"]
        eventually(lambda: (item if item["job"] and item["job"]["state"] == "completed" else None)
                   if (item := stack.fixture_call("snapshot", other_identity)) else None, 75)
        assert item_owner(stack, other_identity) == keys["foreign"]["organization"]
        with web.stream("POST", "/v1/completions", headers=headers("alpha"),
                        json={"prompt": "Rewrite: fixture.", "stream": True, "max_tokens": 20}) as stream:
            assert stream.status_code == 200 and "text/event-stream" in stream.headers["content-type"]
            stamps = [(line, monotonic()) for line in stream.iter_lines() if line.startswith("event:")]
        assert sum(line == "event: delta" for line, _ in stamps) >= 2 and stamps[-1][0] == "event: final"
        assert stamps[-1][1] - next(at for line, at in stamps if line == "event: delta") >= 0.1

        failure = web.post("/v1/completions", json={"prompt": "Rewrite: B27 controlled failure", "max_tokens": 20},
                           headers=headers("alpha"))
        assert failure.status_code in {502, 503}
        counts = stack.fixture_call("invocations")
        assert counts == {"original": 4, "reference": 2, "judge": 2}
        assert stack.fixture_call("redeliver", before["job"]["id"])["duplicate_published"]
        assert stack.fixture_call("snapshot", identity) == before and stack.fixture_call("invocations") == counts
        stage("http_sse_tenant", {"mock_invocations": counts, "synthetic_total": before["settled_usd"],
                                  "request": identity, "attempts": before["attempts"], "job": before["job"]["state"]})
        stage("monitoring", monitor(stack, counts, keys["alpha"]["key"]))
        check_logs(stack, keys)
        # Restart only the isolated API. Preserve PostgreSQL data, keys, and the independent worker.
        stack.call("API restart", ["restart", "api"], timeout=85)
        eventually(lambda: readiness(web, headers("alpha")), 90)
        replay = web.post("/v1/completions", json=body, headers=headers("alpha", idem))
        assert replay.status_code == 200 and replay.headers["x-accounting-id"] == identity
        assert stack.fixture_call("invocations") == counts and stack.fixture_call("snapshot", identity) == before
        stage("restart_and_replay", {"provider_effect": 0, "source_snapshot_preserved": True})
        stack.call("pause disposable Redis", ["pause", "redis"])
        try:
            denied = web.get("/v1/models", headers=headers("alpha"))
            assert denied.status_code == 503
        finally:
            stack.call("unpause disposable Redis", ["unpause", "redis"])
        stage("fail_closed", True)
    check_logs(stack, keys)
    stage("privacy", {"log_secret_signatures": 0, "scope": "last 200 lines per service before and after restart"})
    restore(stack, evidence, identity, before)


def check_logs(stack: Stack, keys: dict) -> None:
    logs = stack.call("privacy audit", ["logs", "--no-color", "--tail", "200", "api", "worker", "web", "otel-collector"],
                      include_stderr=True)
    assert not SECRET.search(logs) and ANSWER_MARKER not in logs and MATH_PROMPT.encode() not in logs
    assert all(row["key"].encode() not in logs for row in keys.values())
    assert all(token.read_bytes().strip() not in logs for token in (stack.directory / "secrets").iterdir()
               if token.name.endswith(("_password", "_token", "api_key")))


def item_owner(stack: Stack, identity: str) -> str:
    return stack.fixture_call("snapshot", identity)["organization"]


def readiness(web, headers) -> bool:
    try:
        return web.get("/v1/models", headers=headers).status_code == 200
    except httpx.TransportError:
        return False


def restore(stack: Stack, evidence: Path, identity: str, expected: dict) -> None:
    overlay = [*stack.live, "--profile", "restore"]
    counts = stack.fixture_call("census")
    archive = stack.exec("postgres", ["pg_dump", "-U", "postgres", "-d", "llm_cost_autopilot", "-Fc"], timeout=60)
    assert archive.startswith(b"PGDMP")
    stack.call("restore target", ["up", "-d", "--wait", "--wait-timeout", "90", "postgres-restore"],
               overlays=overlay, timeout=120)
    stack.call("restore archive", ["exec", "-T", "postgres-restore", "sh", "-ec",
               'PGPASSWORD="$(cat /run/secrets/postgres_migration_password)" exec pg_restore -h 127.0.0.1 '
               '-U autopilot_migrate -d llm_cost_autopilot --single-transaction --exit-on-error --no-owner --no-privileges'],
               overlays=overlay, data=archive, timeout=75)
    stack.call("reapply migration grants", ["run", "--rm", "--no-deps", "-e", "POSTGRES_HOST=postgres-restore", "migrate"])
    assert stack.fixture_call("snapshot", identity, restore=True) == expected
    assert stack.fixture_call("snapshot", identity) == expected
    assert stack.fixture_call("census", restore=True) == counts == stack.fixture_call("census")
    dump(evidence / "restore.json", {"archive_sha256": sha256(archive).hexdigest(), "separate_volume": True,
                                    "financial_job_owner_and_replay_snapshot_matches": True, "row_counts": counts})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["static", "live"])
    parser.add_argument("--compose", help="Path to standalone Compose for static validation")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "live" and (sys.platform != "linux" or os.environ.get("GITHUB_ACTIONS") != "true" or args.compose):
        parser.error("Live execution uses a disposable GitHub Actions Linux runner.")
    prefix = [args.compose] if args.compose else ["docker", "compose"]
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="b27-stack-", dir=os.environ.get("RUNNER_TEMP")) as directory:
        path = Path(directory)
        prepare(path)
        stack = Stack(path, prefix, "autopilot-b27-" + token_hex(6))
        dump(args.output / "compose.json", stack.validation())
        if args.mode == "live":
            try:
                exercise(stack, args.output)
            except Exception as error:
                state = []
                try:
                    data = stack.call("failure state", ["ps", "--all", "--format", "json"], timeout=8)
                    lines = json.loads(data) if data.lstrip().startswith(b"[") else [
                        json.loads(line) for line in data.splitlines() if line]
                    state = [{key: row.get(key) for key in ("Service", "State", "Health", "ExitCode")}
                             for row in lines]
                except (RuntimeError, ValueError, subprocess.TimeoutExpired):
                    pass
                dump(args.output / "failure.json", {"exception": type(error).__name__, "service_states": state})
                raise
            finally:
                # Only the fresh project constructed here is removed.
                stack.call("scoped cleanup", ["down", "--volumes", "--remove-orphans", "--timeout", "12"],
                           overlays=[*stack.live, "--profile", "restore"], timeout=90)
    print(f"{args.mode} deployment checks passed.")


if __name__ == "__main__":
    main()
