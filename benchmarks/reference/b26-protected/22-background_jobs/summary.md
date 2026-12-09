# Durable verification without a live broker

Synthetic cases executed with disposable accounting.

```json
{
  "jobs": 12,
  "states": {
    "completed": 4,
    "interrupted": 2,
    "reconciliation_required": 2,
    "failed": 3,
    "expired": 1
  },
  "sdk_calls": 22,
  "worker_sdk_calls": 10,
  "rediscovered": 1,
  "publications_attempted": 13,
  "unpriced_attempts": 3
}
```
