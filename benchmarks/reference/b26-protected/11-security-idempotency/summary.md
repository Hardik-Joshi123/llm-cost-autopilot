# B22 idempotency

Disposable SQLite and mocked SDKs. SHA-256 `1724a3f8bab145f1b1614955b4eed6207c84316276bfd3d42db642befec3076b`.

~~~json
{
  "requests": 14,
  "sdk_calls": 4,
  "actual_replays": 4,
  "cross_disclosures": 0,
  "durable_counts": {
    "requests": 4,
    "reservations": 4,
    "attempts": 4,
    "jobs": 0
  },
  "local_ms": {
    "authorized_replay": {
      "count": 4,
      "mean": 52.6882249978371,
      "p50": 51.98079999536276,
      "p95": 57.92659999860916,
      "min": 48.864700002013706,
      "max": 57.92659999860916
    }
  }
}
~~~
