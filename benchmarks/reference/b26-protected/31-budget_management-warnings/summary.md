# B19 warnings experiment

Disposable file-backed SQLite (foreign keys on), Windows; synthetic usage and USD prices

Workload SHA-256 `4cb727e8aac6cef1c135b6e6b0c9c2317bca1f98e68c09329d3c2b032158bc5c`

Reproduce with `python -B scripts/evaluate_budget_management.py warnings --output-dir <fresh-directory>`.

```json
{
  "durable_events": 11,
  "pending_repaired": 3,
  "externally_delivered": 0,
  "sdk_invocations": 0,
  "by_metric": {
    "spent": 4,
    "commitment": 4,
    "actual_overrun": 1,
    "commitment_overrun": 1,
    "unresolved": 1
  },
  "local_ms": {
    "competing_reservation_and_warning": {
      "count": 2,
      "mean": 43.392300001869444,
      "p50": 43.392300001869444,
      "p95": 56.70370000007097,
      "min": 30.08090000366792,
      "max": 56.70370000007097
    },
    "settlement_while_event_write_fails": {
      "count": 1,
      "mean": 25.8761000004597,
      "p50": 25.8761000004597,
      "p95": 25.8761000004597,
      "min": 25.8761000004597,
      "max": 25.8761000004597
    },
    "warning_repair": {
      "count": 1,
      "mean": 15.769200006616302,
      "p50": 15.769200006616302,
      "p95": 15.769200006616302,
      "min": 15.769200006616302,
      "max": 15.769200006616302
    },
    "duplicate_settlement_and_warning": {
      "count": 1,
      "mean": 17.056699987733737,
      "p50": 17.056699987733737,
      "p95": 17.056699987733737,
      "min": 17.056699987733737,
      "max": 17.056699987733737
    }
  }
}
```
