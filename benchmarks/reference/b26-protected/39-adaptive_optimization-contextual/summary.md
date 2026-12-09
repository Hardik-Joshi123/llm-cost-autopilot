# B21 contextual

Synthetic workload. SHA-256 `c1a44294f00de9d2fff50ae2b6e9e446235194d3809ff8fca02e611070381412`.

~~~json
{
  "population": 240,
  "frequencies": {
    "0": {
      "gpt-4o-mini": 112,
      "gpt-4o": 8
    },
    "1": {
      "gpt-4o": 116,
      "gpt-4o-mini": 1,
      "claude-haiku-4-5": 3
    }
  },
  "expected_probabilities": {
    "0": {
      "gpt-4o-mini": {
        "numerator": 19,
        "denominator": 20
      },
      "gpt-4o": {
        "numerator": 1,
        "denominator": 20
      }
    },
    "1": {
      "gpt-4o-mini": {
        "numerator": 1,
        "denominator": 30
      },
      "gpt-4o": {
        "numerator": 14,
        "denominator": 15
      },
      "claude-haiku-4-5": {
        "numerator": 1,
        "denominator": 30
      }
    }
  },
  "cold_start_action": null,
  "exploration": 27,
  "simulated_denial": 6,
  "sdk_calls": 1,
  "late_assessments_visible": 1,
  "duplicate_assessments_suppressed": 1,
  "unknown_reward": 20,
  "timing": {
    "assignment_calculation": {
      "count": 240,
      "mean": 0.02096083341408909,
      "p50": 0.018999999156221747,
      "p95": 0.03429999924264848,
      "min": 0.01309999788645655,
      "max": 0.18859999545384198
    },
    "registration": {
      "count": 2,
      "mean": 12.584199990669731,
      "p50": 12.584199990669731,
      "p95": 15.386799990665168,
      "min": 9.781599990674295,
      "max": 15.386799990665168
    },
    "assignment_transaction": {
      "count": 2,
      "mean": 11.644449994491879,
      "p50": 11.644449994491879,
      "p95": 11.803999994299375,
      "min": 11.484899994684383,
      "max": 11.803999994299375
    }
  }
}
~~~
