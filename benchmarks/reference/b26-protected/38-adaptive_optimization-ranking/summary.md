# B21 ranking

Synthetic workload. SHA-256 `b7f00eb6530d54c26bf047374f05e206f578d0478b931434997868a96ea6f50c`.

~~~json
{
  "workload": 30,
  "matched": 28,
  "arms": {
    "baseline": {
      "correct": 24,
      "delivered": 30,
      "known_cost": 28
    },
    "adaptive": {
      "correct": 23,
      "delivered": 30,
      "known_cost": 28
    }
  },
  "baseline_usd": "0.00674",
  "adaptive_usd": "0.00576",
  "difference_usd": "-0.00098",
  "relative_change": "-0.1454005934718100890207715134",
  "correct_delivery_difference": "-0.03333333333333333333333333333",
  "sdk_calls": 0,
  "timing": {
    "registration": {
      "count": 1,
      "mean": 35.90919999987818,
      "p50": 35.90919999987818,
      "p95": 35.90919999987818,
      "min": 35.90919999987818,
      "max": 35.90919999987818
    },
    "baseline_ranking": {
      "count": 2,
      "mean": 0.5655999993905425,
      "p50": 0.5655999993905425,
      "p95": 0.5902999982936308,
      "min": 0.5409000004874542,
      "max": 0.5902999982936308
    },
    "bounded_history": {
      "count": 2,
      "mean": 558.0689499984146,
      "p50": 558.0689499984146,
      "p95": 575.7035999995423,
      "min": 540.4342999972869,
      "max": 575.7035999995423
    },
    "adaptive_scoring": {
      "count": 2,
      "mean": 8.192199995392002,
      "p50": 8.192199995392002,
      "p95": 13.234800004283898,
      "min": 3.1495999865001068,
      "max": 13.234800004283898
    }
  }
}
~~~
