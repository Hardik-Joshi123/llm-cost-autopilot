# B19 allocation experiment

Disposable file-backed SQLite (foreign keys on), Windows; synthetic usage and USD prices

Workload SHA-256 `e00e96991345526db75225e813332db220b5ee5d7a3ba78b588b390754eec85e`

Reproduce with `python -B scripts/evaluate_budget_management.py allocation --output-dir <fresh-directory>`.

```json
{
  "guarded_actual_mock_attempts": 20,
  "guarded_known_usd": "0.241056",
  "guarded_incomplete_attempts": 9,
  "breakdowns": {
    "by_provider": {
      "openai": "0.240856",
      "anthropic": "0.000200"
    },
    "by_reported_model": {
      "openai/gpt-4o-mini": "0.240548",
      "anthropic/claude-sonnet-5": "0.000200",
      "openai/gpt-4o": "0.000308"
    },
    "by_purpose": {
      "original": "0.240466",
      "retry": "0.000082",
      "fallback": "0.000200",
      "escalation": "0.000094",
      "reference": "0.000112",
      "judge": "0.000102"
    }
  },
  "synthetic_corrected_usd": "0.000360",
  "synthetic_later_subtotal_usd": "0.000100",
  "unattributed_attempts": 24,
  "local_ms": {
    "allocation_query": {
      "count": 2,
      "mean": 4.799899994395673,
      "p50": 4.799899994395673,
      "p95": 6.512499996460974,
      "min": 3.0872999923303723,
      "max": 6.512499996460974
    },
    "allocation_integrity": {
      "count": 2,
      "mean": 3.2030000002123415,
      "p50": 3.2030000002123415,
      "p95": 3.4223000111524016,
      "min": 2.9836999892722815,
      "max": 3.4223000111524016
    }
  }
}
```
