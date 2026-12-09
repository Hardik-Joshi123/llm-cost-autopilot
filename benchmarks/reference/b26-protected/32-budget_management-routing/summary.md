# B19 routing experiment

Disposable file-backed SQLite (foreign keys on), Windows; synthetic usage and USD prices

Workload SHA-256 `120548b6bcd8734518a830822e2f37a86a0115ccfdf7208611bd69eb138915fb`

Reproduce with `python -B scripts/evaluate_budget_management.py routing --output-dir <fresh-directory>`.

```json
{
  "existing": {
    "requests": 20,
    "sdk_invocations": 22,
    "delivered": 17,
    "correct_fixture_deliveries": 16,
    "known_usd": "0.247720",
    "complete_costs": 14,
    "selected": {
      "gpt-4o": 15,
      "gpt-4o-mini": 2
    },
    "financially_denied": 0,
    "candidate_financial_reasons": {},
    "local_ms": {
      "count": 20,
      "mean": 114.78313999905367,
      "p50": 99.46679999848129,
      "p95": 227.0003000012366,
      "min": 1.4870000013615936,
      "max": 229.01910000655334
    }
  },
  "guarded": {
    "requests": 20,
    "sdk_invocations": 4,
    "delivered": 2,
    "correct_fixture_deliveries": 2,
    "known_usd": "0.000910",
    "complete_costs": 3,
    "selected": {
      "gpt-4o": 1,
      "gpt-4o-mini": 2
    },
    "financially_denied": 14,
    "candidate_financial_reasons": {},
    "local_ms": {
      "count": 20,
      "mean": 67.15668499964522,
      "p50": 47.719549998873845,
      "p95": 180.064099986339,
      "min": 1.38159999914933,
      "max": 254.45559999207035
    }
  },
  "budget-aware": {
    "requests": 20,
    "sdk_invocations": 17,
    "delivered": 12,
    "correct_fixture_deliveries": 11,
    "known_usd": "0.241578",
    "complete_costs": 11,
    "selected": {
      "gpt-4o": 1,
      "gpt-4o-mini": 12
    },
    "financially_denied": 5,
    "candidate_financial_reasons": {
      "fits_snapshot": 16,
      "capacity_unavailable": 13,
      "price_unavailable": 1,
      "provider_transition_not_authorized": 1,
      "circuit_open": 1,
      "unresolved_exposure": 2
    },
    "local_ms": {
      "count": 20,
      "mean": 141.93579500206397,
      "p50": 143.55509999586502,
      "p95": 276.03130000352394,
      "min": 1.6598999936832115,
      "max": 323.6843000049703
    }
  },
  "component_ms": {
    "policy_validation": {
      "count": 20,
      "mean": 0.028604998078662902,
      "p50": 0.024349996238015592,
      "p95": 0.043100008042529225,
      "min": 0.021100000594742596,
      "max": 0.07369999366346747
    },
    "snapshot": {
      "count": 20,
      "mean": 1.1638799995125737,
      "p50": 1.086550000763964,
      "p95": 1.687700001639314,
      "min": 0.9473999962210655,
      "max": 1.7413000023225322
    },
    "candidate_classification": {
      "count": 20,
      "mean": 0.004524999530985951,
      "p50": 0.004249995981808752,
      "p95": 0.007199996616691351,
      "min": 0.0032999960239976645,
      "max": 0.00859999272506684
    }
  }
}
```
