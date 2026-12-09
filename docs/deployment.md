# Single-host deployment runbook

The production Compose stack runs the authenticated API, durable verification worker, PostgreSQL, Redis and React console. Continue using the separate existing development Compose file for development. Use a dedicated Linux Docker host or compatible Linux container engine with Compose v2.24.4 or later.

The API and worker launch with guarded budgets and trusted tenant-scoped replay. Keep the same replay indexing key and encryption keyrings when replacing or restoring the stack. See the [CI and release runbook](ci-cd.md) for verification and reviewed image publication.

## Prepare and launch

1. Choose a stable project name. Reserve private subnets 172.31.241.0/24 for edge and 172.31.242.0/24 for optional scraping. Resolve subnet conflicts before starting. If the edge address changes, update both the web network address and AUTOPILOT_PROXY_IP. If the worker address changes, update Compose, the worker bind and Prometheus together.
2. Copy .env.production.example into an operator-only directory outside the build context and set absolute paths. Pass this file explicitly as the Compose interpolation source.
3. Put approved copies of rate-limit.json, verification.json and reliability.json in AUTOPILOT_POLICY_DIR. Use the examples in config/ as references. Review shared quota, verification eligibility, judge models, billing effects and unique circuit namespace. Only use paid providers explicitly authorized by the deployment operator.
4. Provision secrets as described below and verify access for each container reader. Keep the same indexing and encryption keys across replacements and restores.
5. Enable individual providers through the supplied compose.providers.example.yml pattern. Mount only the corresponding existing B23 secret filename into the API and worker. Set AUTOPILOT_OLLAMA_BASE_URL only for a trusted, configured external Ollama service. This stack starts no Ollama daemon and pulls no models. Infrastructure readiness requires no provider credentials.

```sh
docker compose --env-file /srv/autopilot/production.env -p autopilot -f docker-compose.prod.yml config --quiet
docker compose --env-file /srv/autopilot/production.env -p autopilot -f docker-compose.prod.yml build api web
docker compose --env-file /srv/autopilot/production.env -p autopilot -f docker-compose.prod.yml up -d --no-build
docker compose --env-file /srv/autopilot/production.env -p autopilot -f docker-compose.prod.yml ps -a
```

The base file publishes HTTP on 127.0.0.1:8080. For external use, set AUTOPILOT_PUBLIC_BIND to the intended host IPv4 address, AUTOPILOT_PUBLIC_HOST to the public certificate DNS name, and AUTOPILOT_TLS_DIR to the certificate directory. Add the HTTPS overlay on every Compose invocation for that deployment. It replaces loopback HTTP with HTTP redirect and HTTPS listeners. Nginx redirects to the configured hostname and applies HSTS on HTTPS. Maintain a trusted certificate provisioning and renewal procedure. Keep private keys outside all build contexts.

```sh
docker compose --env-file /srv/autopilot/production.env -p autopilot -f docker-compose.prod.yml -f deploy/docker/compose.https.yml config --quiet
docker compose --env-file /srv/autopilot/production.env -p autopilot -f docker-compose.prod.yml -f deploy/docker/compose.https.yml up -d --no-build
```

Assign a unique AUTOPILOT_IMAGE_TAG per release. API, worker and migrator share the pinned Python image. Retain the image references and update base digests through a dedicated security review. The React static image takes the locked Vite build, runs unprivileged Nginx, and serves the API on the same origin. The console holds platform keys in memory. The classifier artifact is bundled and is available for approved shadow inference. Use only trusted joblib files. Model and pricing registries stay in the package.

## Secrets and operator configuration

| Source filename | Authorized readers | Format and use |
| --- | --- | --- |
| postgres_super_password | PostgreSQL | Independent random hexadecimal string, 64–128 characters |
| postgres_migration_password | PostgreSQL initialization and migrator | Independent random hexadecimal string, 64–128 characters |
| postgres_runtime_password | PostgreSQL initialization, API, worker | Independent random hexadecimal string, 64–128 characters |
| redis_password | Redis, API, worker | Independent random hexadecimal string, 64–128 characters |
| request_idempotency_key | API, worker | Existing canonical Fernet-format stable indexing key. Preserve exactly |
| replay_keyring, background_keyring | API, worker | B23 version-1 keyring JSON, with purpose replay and worker respectively. Preserve active and permitted previous key material |
| openai_api_key, anthropic_api_key, gemini_api_key | API, worker if explicitly configured | One existing operator-managed provider credential per file |
| site_certificate, site_key | HTTPS web | Operator-managed PEM chain and private key |
| gateway_metrics_token, worker_metrics_token | Corresponding producer and Prometheus | Distinct printable operator bearer values, 32–256 characters |
| collector_certificate, collector_key, collector_ca | Collector cert and key, producers read CA | PEM cert with DNS SAN otel-collector and separate matching key and trust anchor |
| grafana_admin_password | Grafana | Random hexadecimal string, 64–128 characters, for a fresh Grafana volume |

Use protected directories and one credential per file. For password and token files use a single ASCII line with an optional LF terminator. Compose file-backed secrets are bind mounts. Set ownership and mode or ACLs for the actual container readers, including shared files. Backend and Collector UID is 10001, web UID is 101, Prometheus UID is 65532, and Grafana UID is 472. Verify the effective PostgreSQL and Redis service users and all file access on the target engine. Keep files inaccessible to unrelated users. Compose interpolation and application policy files contain public configuration only. The production launcher rejects inline overrides of the B23 secret fields. Telemetry rejects a metrics token supplied both inline and through a file. For existing legacy encrypted worker payloads, retain the prior background_payload_key via an explicitly authorized mount and follow the B23 key-retirement procedure. Preserve approved configuration, stable index key and retained keyrings separately from the database archive.

## Startup, shutdown and maintenance

- The official PostgreSQL entry point initializes an empty volume and creates separate superuser, migration owner and unprivileged application login. Runtime permissions are connect, schema use, table DML and sequence use. The runtime login cannot modify the Alembic version or run schema DDL. For an existing volume, verify role ownership, default grants, locale, authentication and revision before attachment. The application continues enforcing tenant ownership.
- The PostgreSQL TCP readiness probe gates the one-shot migrator. The migrator obtains a PostgreSQL transaction advisory lock on its Alembic connection and upgrades to the packaged head. An unsuccessful migration gates application startup. Each long-running Python role independently checks the exact installed revision and authenticated Redis PING. API also uses its existing production lifespan to validate security, policies, retained encryption and durable verification.
- API readiness is loopback-only and returns 204 or an empty 503. Worker health verifies its Celery ready PID and Redis credentials. A controlled job is required to demonstrate end-to-end worker delivery. Optional telemetry is outside core readiness. Long-running services use unless-stopped. A health error alone does not trigger a restart. Inspect Compose state and service logs before restarting.
- Nginx replaces incoming forwarding identity with its socket peer and sends it on the private edge. Generic Uvicorn proxy handling is disabled. A narrowly scoped ASGI wrapper accepts the private forwarding information from that Nginx address only, then passes the verified peer to B23 ingress quotas. If a load balancer or NAT changes which peer Nginx sees, evaluate the impact of shared quota identity before deployment.
- Nginx disables response buffering and upstream retries. SSE streams with no bytes for 75 seconds can time out. Nginx drains with SIGQUIT and 85 seconds of grace. Uvicorn gets 45 seconds to drain within 60 seconds. Celery gets 120 seconds for warm shutdown. Closing the proxy or stopping the worker does not establish upstream cancellation. Preserve possible-dispatch charges and use durable reconciliation. Telemetry flushing is bounded and local logs rotate. Proxy access logs and API access logs are disabled to avoid recording raw request URLs.

Use existing trusted maintenance interfaces from the application image. For example, use Compose exec on the API container and run python -m llm_cost_router.workers.admin status with the job UUID. Available actions also include recover-unstarted, republish and expire. Review durable evidence before invoking them. For initial organization and owner provisioning, use IdentityStore.bootstrap from an operator-only Python script and transfer the returned initial token directly to a protected store. Keep platform credentials out of stdout, process arguments and shell history. Continue ordinary issue/revoke via IdentityStore with the authenticated principal. Use TenantAdmin for budget and reconciliation mutations and supported policy registration, approval and activation. Versioned policy operations require the existing routing prerequisites.

Use python -m llm_cost_router.auth.maintenance check-keyring with the intended purpose and approved read-only proposed keyring. Use auth.maintenance retain with an approved policy and time cutoff as a dry run. Execute only with separate authorization. No job recovery, financial mutation, destructive retention, or key rotation is automatic at startup.

Redis DB 0 is both Celery broker and shared quota/circuit coordination. Logical DB numbers provide namespace convenience. Each authenticated Redis runs AOF with appendfsync everysec and noeviction. A crash risks losing recent messages, quota buckets and circuit state. Redis failure closes protected ingress, and successfully reconnecting does not show which historical keys survived. Restrict affected traffic during assessment and reconcile in PostgreSQL. The job queue is llm-cost-verification and Celery uses solo concurrency, prefetch one, existing acknowledgments and durable fencing. Duplicate delivery remains possible. Missing broker state cannot authorize another provider call.

## Monitoring

Provision AUTOPILOT_MONITORING_DIR and add the overlay and explicit profile. Keep both omitted for core-only startup.

```sh
docker compose --env-file /srv/autopilot/production.env -p autopilot -f docker-compose.prod.yml -f deploy/docker/compose.monitoring.yml --profile monitoring config --quiet
docker compose --env-file /srv/autopilot/production.env -p autopilot -f docker-compose.prod.yml -f deploy/docker/compose.monitoring.yml --profile monitoring up -d --no-build
```

The isolated ingest network contains the API, worker and OTLP/HTTP protobuf collector. Verify collector SAN, CA trust and expiry. The collector retains B25 memory limiting and batching with basic diagnostic output. Its configuration supports observing receipt and processing. It has no durable trace storage, external export, or public ingest port. Prometheus scrapes exactly one API and one private single-process worker target using distinct operator bearer files. Grafana uses the existing five dashboards, direct internal Prometheus URL, an operator login, and local port 3000. Use an operator SSH tunnel for remote access. Its initial admin file applies to a fresh Grafana database. Rotate through Grafana after initialization. The six B25 alerts evaluate every 30 seconds with no notification destination. Check Prometheus Targets and the up metric when panels have no sample data.

| Volume | Contents and priority |
| --- | --- |
| postgres_data | Authoritative financial, tenant, replay, job and audit data. Essential |
| redis_data | AOF for shared broker and coordination. Reconcile against PostgreSQL after failures |
| prometheus_data | Rebuildable monitoring history. Defaults to seven days and 1 GB retention targets with WAL headroom |
| grafana_data | Operator accounts and state. Dashboards are reproducibly provisioned from source |

No infrastructure service port is published except the web boundary and optional Grafana loopback. Core configured memory ceilings are 512 MiB PostgreSQL, 384 MiB Redis, 768 MiB API, 640 MiB worker and 96 MiB web. The short-lived migrator is capped at 384 MiB. PostgreSQL caps connections at 60, and each Python pool can occupy 15 connections. Redis defaults to 128 MB key memory. The monitoring services add up to approximately 960 MiB. Actual memory, CPU, startup, AOF rewrite and image-size measurements require the target architecture. Leave monitoring off on a small laptop unless testing it. Horizontal scaling requires separate connection-budget, private trust, quota/circuit, worker discovery, telemetry instance and deduplicated scrape validation.

## Backup, recovery and upgrades

Use a protected shell and a protected archive path on the Docker host. Record deployment image, policy references, backup checksum and key inventory securely. Copy the stable index key and in-use current and previous encryption keys through a separate restricted backup process.

```sh
umask 077
docker compose --env-file /srv/autopilot/production.env -p autopilot -f docker-compose.prod.yml exec -T --user postgres postgres pg_dump -U postgres -d llm_cost_autopilot -Fc > /secure/backups/autopilot.dump
sha256sum /secure/backups/autopilot.dump > /secure/backups/autopilot.dump.sha256
```

Restore only into an explicitly selected empty target with a unique project name and its own volumes. Verify the archive checksum, server name, database name and empty app schema. Start only the target PostgreSQL and allow it to initialize the target role credentials. Use the migration owner without granting superuser access to the runtime.

```sh
docker compose --env-file /srv/autopilot/restore.env -p autopilot-restore -f docker-compose.prod.yml exec -T postgres sh -c 'PGPASSWORD="$(cat /run/secrets/postgres_migration_password)" exec pg_restore -h 127.0.0.1 -U autopilot_migrate -d llm_cost_autopilot --exit-on-error --single-transaction --no-owner --no-privileges' < /secure/backups/autopilot.dump
```

Compare the restored revision to the selected release's head. Compare source-recorded request, attempt, replay, reservation, job and tenant-ownership counts and known-charge totals. Validate keyring availability, authorized replay, and role grants before promoting the target. Use the controlled migrator for the correct grants and compatible upgrades. Restore validation on real PostgreSQL is pending.

For an upgrade, verify a backup, known-good image references and policy compatibility, quiesce application writers where required, then execute the migration once. Inspect its exit code and verify schema revision, readiness, authenticated operations, ledger/replay and representative worker behavior. An image rollback needs a compatible schema, and a schema downgrade requires separate assessment of accounting and data protections. Keep original volumes intact.

For a quiesced core upgrade, change the release tag in the operator env file, verify PostgreSQL and Redis are healthy, and use the existing Compose project. Include the existing overlays in each command if deployed.

```sh
docker compose --env-file /srv/autopilot/production.env -p autopilot -f docker-compose.prod.yml stop web worker api
docker compose --env-file /srv/autopilot/production.env -p autopilot -f docker-compose.prod.yml build api web
docker compose --env-file /srv/autopilot/production.env -p autopilot -f docker-compose.prod.yml up --no-deps --no-build --force-recreate --exit-code-from migrate migrate
# Proceed only after the migration exits 0 and the installed revision agrees with the release.
docker compose --env-file /srv/autopilot/production.env -p autopilot -f docker-compose.prod.yml up -d --no-build
```

## Troubleshooting

| Symptom | Checks |
| --- | --- |
| Initial PostgreSQL or migration failure | Confirm the selected volume, role identity, mounted passwords, schema grants and revision. Inspect sanitized logs before restarting |
| Authentication or quota failure | Confirm authorized key and project, approved quota policy, Redis access and source address identity |
| Worker startup failure or pending delivery | Confirm SQL/RBAC configuration, retained job keyrings, broker credentials, queue and actual durable job state |
| Stream stalls or terminates | Check provider deadline and proxy idle timeout. Resolve accounting or replay evidence before retrying |
| Collector and dashboards show no data | Confirm the explicit profile and private trust, expected targets, a sampled event, the query window and rule load status |
| Disk pressure | Inspect PostgreSQL and Redis persistence separately from Prometheus WAL and container log limits. Retain authoritative volumes |

For planned stops use docker compose stop with the same configuration. Never use a volume-removing teardown on a deployment with data.

[Compose secrets](https://docs.docker.com/compose/how-tos/use-secrets/) · [Compose startup order](https://docs.docker.com/compose/how-tos/startup-order/) · [Nginx proxy module](https://nginx.org/en/docs/http/ngx_http_proxy_module.html) · [Prometheus config](https://prometheus.io/docs/prometheus/latest/configuration/configuration/) · [Collector config](https://opentelemetry.io/docs/collector/configuration/)
