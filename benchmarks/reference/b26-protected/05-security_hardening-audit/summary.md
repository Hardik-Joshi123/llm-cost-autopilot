# B23 audit

Disposable SQLite and synthetic inputs. SHA-256 `fced0739ddb4e802c562f4d87e2f09906de9bb98ca28ce4557a072b3fd459869`.

~~~json
{
  "statuses": {
    "200": 1,
    "429": 1,
    "401": 1,
    "404": 1
  },
  "events": {
    "organization_bootstrapped": 2,
    "project_created": 2,
    "credential_issued": 6,
    "budget_created": 2,
    "budget_period_created": 2,
    "membership_changed": 1,
    "project_role_changed": 1,
    "permission_denied": 1,
    "credential_revoked": 1,
    "budget_capacity_changed": 1,
    "policy_registered": 2,
    "policy_approved": 2,
    "policy_activated": 2,
    "policy_rolled_back": 1,
    "experiment_registered": 1,
    "experiment_started": 1,
    "experiment_stopped": 1,
    "authentication_accepted": 2,
    "rate_limit_denied": 1,
    "authentication_denied": 1,
    "object_access_denied": 1
  },
  "mandatory_failure_rolled_back": 1,
  "denial_projection_failure": 1,
  "known_usd": "0.000080",
  "sdk_calls": 1,
  "durable": {
    "requests": 1,
    "reservations": 1,
    "attempts": 1,
    "jobs": 0
  },
  "local_ms": {
    "scoped_query": {
      "count": 12,
      "mean": 5.652166667762988,
      "p50": 5.327250000846107,
      "p95": 8.231200001318939,
      "min": 4.7768999938853085,
      "max": 8.231200001318939
    }
  }
}
~~~
