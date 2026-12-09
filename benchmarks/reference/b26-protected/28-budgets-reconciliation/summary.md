# B18 reconciliation experiment

Disposable file-backed SQLite (foreign keys on), Windows; synthetic usage and USD prices

Workload SHA-256 `45004c15f0bdb6869cc48a3ac55cdd978f1a71bf5aa8b7e8db3dfe1cbb0c8bbf`

Reproduce with `python -B scripts/evaluate_budgets.py reconciliation --output-dir <fresh-directory>`.

```json
{
  "cases": 10,
  "sdk_invocations": 0,
  "states": {
    "settled": 5,
    "unresolved": 3,
    "released": 1,
    "dispatched": 1
  },
  "local_ms": {
    "settle": {
      "count": 8,
      "mean": 13.755137499174452,
      "p50": 13.94609999988461,
      "p95": 16.39999999315478,
      "min": 10.887800002819858,
      "max": 16.39999999315478
    },
    "duplicate_terminal": {
      "count": 9,
      "mean": 10.608311110344301,
      "p50": 10.024299990618601,
      "p95": 13.865100001567043,
      "min": 9.246300003724173,
      "max": 13.865100001567043
    },
    "reconstruct": {
      "count": 10,
      "mean": 4.908959999738727,
      "p50": 4.854749997321051,
      "p95": 5.8579000033205375,
      "min": 4.30249999044463,
      "max": 5.8579000033205375
    },
    "release": {
      "count": 1,
      "mean": 18.833200010703877,
      "p50": 18.833200010703877,
      "p95": 18.833200010703877,
      "min": 18.833200010703877,
      "max": 18.833200010703877
    },
    "correct": {
      "count": 1,
      "mean": 21.559200002229773,
      "p50": 21.559200002229773,
      "p95": 21.559200002229773,
      "min": 21.559200002229773,
      "max": 21.559200002229773
    }
  }
}
```
