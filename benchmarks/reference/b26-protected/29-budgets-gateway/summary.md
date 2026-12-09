# B18 gateway experiment

Disposable file-backed SQLite (foreign keys on), Windows; synthetic usage and USD prices

Workload SHA-256 `eae7fd407e51c52d6f49923b6cdb62d551855fb334f3c8c721bacba4ed4c8b4a`

Reproduce with `python -B scripts/evaluate_budgets.py gateway --output-dir <fresh-directory>`.

```json
{
  "off": {
    "scenarios": 14,
    "sdk_invocations": 24,
    "purposes": {
      "original": 14,
      "retry": 4,
      "fallback": 2,
      "escalation": 2,
      "reference": 1,
      "judge": 1
    },
    "answers": 12,
    "known_usd": "0.241514",
    "complete_request_costs": 7,
    "completed_verification": 3,
    "local_ms": {
      "count": 14,
      "mean": 162.53460714090448,
      "p50": 129.52764999499777,
      "p95": 528.5481000028085,
      "min": 59.98649999673944,
      "max": 528.5481000028085
    }
  },
  "guarded": {
    "scenarios": 14,
    "sdk_invocations": 20,
    "purposes": {
      "original": 13,
      "retry": 3,
      "fallback": 1,
      "escalation": 1,
      "reference": 1,
      "judge": 1
    },
    "answers": 8,
    "known_usd": "0.241056",
    "complete_request_costs": 6,
    "completed_verification": 3,
    "local_ms": {
      "count": 14,
      "mean": 177.84860714475923,
      "p50": 156.48734999558656,
      "p95": 598.7770000065211,
      "min": 37.9252999991877,
      "max": 598.7770000065211
    }
  }
}
```
