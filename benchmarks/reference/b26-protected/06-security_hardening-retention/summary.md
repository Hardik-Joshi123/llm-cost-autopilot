# B23 retention

Disposable SQLite and synthetic inputs. SHA-256 `4ff068eba0f25e28011f616555622f3ad4193ba6dee6b575fe0394ba3cb42dbd`.

~~~json
{
  "population": 3,
  "candidates_in_first_batch": 2,
  "removed": 2,
  "boundary_retained": 1,
  "further_eligible": 1,
  "replays": 1,
  "sdk_calls": 2,
  "preserved": {
    "requests": 2,
    "reservations": 2,
    "attempts": 2,
    "jobs": 2
  },
  "audit": {
    "organization_bootstrapped": 1,
    "project_created": 1,
    "credential_issued": 1,
    "budget_created": 1,
    "budget_period_created": 1,
    "authentication_accepted": 3,
    "authentication_denied": 2,
    "audit_retention_executed": 1,
    "replay_access": 1
  },
  "local_ms": {
    "dry_run": {
      "count": 1,
      "p50": 2.1560000022873282
    },
    "execute": {
      "count": 1,
      "p50": 10.815400004503317
    }
  }
}
~~~
