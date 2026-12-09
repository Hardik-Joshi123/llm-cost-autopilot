# Controlled provider fallback

Synthetic cases executed with disposable accounting.

```json
{
  "baseline": {
    "requests": 19,
    "completed": 2,
    "terminal_failures": 17,
    "deadline_failures": 1,
    "provider_invocations": 27,
    "purposes": {
      "original": 17,
      "retry": 10
    },
    "retry_successes": 1,
    "retry_decisions": {
      "retry_authorized": 11,
      "attempt_limit": 9,
      "failure_excluded": 1,
      "delay_exceeds_allowance": 1
    },
    "known_by_purpose_usd": {
      "original": "0.000076",
      "retry": "0.000076"
    },
    "known_subtotal_usd": "0.000152",
    "fully_accounted_requests": 1,
    "complete_population_known": false,
    "unknown_cost_attempts": 25,
    "health_statuses": {
      "healthy": 2,
      "unavailable": 14,
      "unknown": 3
    },
    "timing_ms": {
      "app_total": {
        "count": 19,
        "mean": 96.7084421044044,
        "p50": 110.6632000009995,
        "p95": 180.90099999972153,
        "min": 28.401200004736893,
        "max": 180.90099999972153
      },
      "through_body": {
        "count": 18,
        "mean": 98.99675000067671,
        "p50": 110.85725000157254,
        "p95": 180.3160000126809,
        "min": 28.258000005735084,
        "max": 180.3160000126809
      }
    },
    "original_completions": 1,
    "fallback_success": 0,
    "fallback_failed": 0,
    "fallback_blocked": 0
  },
  "enabled": {
    "requests": 19,
    "completed": 4,
    "terminal_failures": 15,
    "deadline_failures": 3,
    "provider_invocations": 30,
    "purposes": {
      "original": 17,
      "retry": 10,
      "fallback": 3
    },
    "retry_successes": 1,
    "retry_decisions": {
      "retry_authorized": 11,
      "attempt_limit": 9,
      "failure_excluded": 1,
      "delay_exceeds_allowance": 1
    },
    "known_by_purpose_usd": {
      "original": "0.000076",
      "retry": "0.000076",
      "fallback": "0.000336"
    },
    "known_subtotal_usd": "0.000488",
    "fully_accounted_requests": 2,
    "complete_population_known": false,
    "unknown_cost_attempts": 26,
    "health_statuses": {
      "healthy": 2,
      "unavailable": 14,
      "unknown": 3
    },
    "timing_ms": {
      "app_total": {
        "count": 19,
        "mean": 105.5200631572485,
        "p50": 112.69390000961721,
        "p95": 197.49799999408424,
        "min": 27.92210000916384,
        "max": 197.49799999408424
      },
      "through_body": {
        "count": 18,
        "mean": 107.82412777755073,
        "p50": 116.2372500039055,
        "p95": 197.29389999702107,
        "min": 27.798399998573586,
        "max": 197.29389999702107
      }
    },
    "original_completions": 1,
    "fallback_success": 2,
    "fallback_failed": 1,
    "fallback_blocked": 7
  }
}
```
