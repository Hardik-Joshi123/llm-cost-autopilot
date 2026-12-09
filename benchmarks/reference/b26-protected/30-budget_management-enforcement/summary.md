# B19 enforcement experiment

Disposable file-backed SQLite (foreign keys on), Windows; synthetic usage and USD prices

Workload SHA-256 `f16364cd02eccbacc996d509fda90300031f25b5641fc9f2e60918b5f732721b`

Reproduce with `python -B scripts/evaluate_budget_management.py enforcement --output-dir <fresh-directory>`.

```json
{
  "gateway": {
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
        "mean": 168.22582857379788,
        "p50": 125.98224999965169,
        "p95": 539.3138000072213,
        "min": 72.12140000774525,
        "max": 539.3138000072213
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
        "mean": 193.24072856917545,
        "p50": 127.00909999693977,
        "p95": 567.6205000054324,
        "min": 48.083200003020465,
        "max": 567.6205000054324
      }
    }
  },
  "competing": {
    "contenders": 6,
    "accepted": 4,
    "denied": 2,
    "sdk_invocations": 0,
    "local_ms": {
      "competing_acquire": {
        "count": 6,
        "mean": 34.35504999894571,
        "p50": 33.38005000114208,
        "p95": 58.86679999821354,
        "min": 11.15649999701418,
        "max": 58.86679999821354
      },
      "duplicate": {
        "count": 2,
        "mean": 2.2621000025537796,
        "p50": 2.2621000025537796,
        "p95": 2.6000000070780516,
        "min": 1.9241999980295077,
        "max": 2.6000000070780516
      },
      "settle": {
        "count": 2,
        "mean": 21.47559999866644,
        "p50": 21.47559999866644,
        "p95": 29.946800001198426,
        "min": 13.004399996134453,
        "max": 29.946800001198426
      },
      "reconstruct": {
        "count": 2,
        "mean": 5.238099998678081,
        "p50": 5.238099998678081,
        "p95": 5.242100000032224,
        "min": 5.234099997323938,
        "max": 5.242100000032224
      },
      "budget_resolution": {
        "count": 24,
        "mean": 1.5428791666636243,
        "p50": 1.5009500057203695,
        "p95": 1.8314000044483691,
        "min": 1.3621000107377768,
        "max": 1.8580000032670796
      },
      "proposal": {
        "count": 80,
        "mean": 0.05036375077906996,
        "p50": 0.04859999899053946,
        "p95": 0.060999998822808266,
        "min": 0.046200002543628216,
        "max": 0.09359999967273325
      }
    }
  },
  "repository_denials": {
    "charge_bound_unavailable": 1,
    "unresolved_exposure": 1,
    "capacity_unavailable": 1
  }
}
```
