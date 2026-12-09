# B23 rate-limit

Disposable SQLite and synthetic inputs. SHA-256 `d0f94177318324cfcf9c5462f55efe08808d43d6af8f742452baba88f2bbbe4b`.

~~~json
{
  "simultaneous": 11,
  "accepted": 10,
  "retry_after": 1,
  "remaining_at_zero": 0,
  "refill_3s": 6,
  "statuses": {
    "200": 3,
    "429": 1,
    "503": 1,
    "401": 1
  },
  "retry_header_extra_check": 429,
  "calls": 2,
  "durable": {
    "requests": 2,
    "reservations": 2,
    "attempts": 2,
    "jobs": 0
  },
  "audit": {
    "organization_bootstrapped": 1,
    "project_created": 1,
    "credential_issued": 1,
    "budget_created": 1,
    "budget_period_created": 1,
    "authentication_accepted": 3,
    "replay_access": 1,
    "rate_limit_denied": 2,
    "rate_limit_unavailable": 1,
    "authentication_denied": 1
  },
  "local_ms": {
    "ingress": {
      "count": 6,
      "mean": 0.02215000131400302,
      "p50": 0.02425000275252387,
      "p95": 0.02510000194888562,
      "min": 0.012100004823878407,
      "max": 0.02510000194888562
    },
    "authenticated": {
      "count": 5,
      "mean": 0.0267800030997023,
      "p50": 0.026900001103058457,
      "p95": 0.03090000245720148,
      "min": 0.023300002794712782,
      "max": 0.03090000245720148
    }
  },
  "gateway_ms": {
    "count": 6,
    "mean": 69.78665000012067,
    "p50": 30.277050005679484,
    "p95": 204.6187999949325,
    "min": 7.770000011078082,
    "max": 204.6187999949325
  }
}
~~~
