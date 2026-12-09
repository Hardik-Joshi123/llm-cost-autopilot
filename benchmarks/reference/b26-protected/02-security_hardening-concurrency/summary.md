# B23 concurrency

Disposable SQLite and synthetic inputs. SHA-256 `393612758c9a4f72a4c9dc353ec74551f966cc8d260acfd69233db5b71018da9`.

~~~json
{
  "a": {
    "200": 5,
    "429": 1
  },
  "b": {
    "200": 3
  },
  "b_remaining": 5,
  "sdk_calls": 8,
  "durable": {
    "requests": 8,
    "reservations": 8,
    "attempts": 8,
    "jobs": 0
  },
  "audit": {
    "organization_bootstrapped": 2,
    "project_created": 2,
    "credential_issued": 2,
    "budget_created": 2,
    "budget_period_created": 2,
    "authentication_accepted": 8,
    "rate_limit_denied": 1
  }
}
~~~
