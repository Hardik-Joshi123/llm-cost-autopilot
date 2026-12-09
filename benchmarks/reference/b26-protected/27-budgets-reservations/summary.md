# B18 reservations experiment

Disposable file-backed SQLite (foreign keys on), Windows; synthetic usage and USD prices

Workload SHA-256 `4eabf26a4a8dc0d3d63c4a16a5a15e66e47c6a91ded93abc7b18c080121717b1`

Reproduce with `python -B scripts/evaluate_budgets.py reservations --output-dir <fresh-directory>`.

```json
{
  "contenders": 6,
  "accepted": 4,
  "denied": 2,
  "sdk_invocations": 0,
  "local_ms": {
    "competing_acquire": {
      "count": 6,
      "mean": 43.43071666517062,
      "p50": 39.51229999802308,
      "p95": 79.7415999986697,
      "min": 13.192200000048615,
      "max": 79.7415999986697
    },
    "duplicate": {
      "count": 2,
      "mean": 4.486950005230028,
      "p50": 4.486950005230028,
      "p95": 4.740800010040402,
      "min": 4.233100000419654,
      "max": 4.740800010040402
    },
    "settle": {
      "count": 2,
      "mean": 18.559949996415526,
      "p50": 18.559949996415526,
      "p95": 24.912999986554496,
      "min": 12.206900006276555,
      "max": 24.912999986554496
    },
    "reconstruct": {
      "count": 2,
      "mean": 6.44425000064075,
      "p50": 6.44425000064075,
      "p95": 7.106800010660663,
      "min": 5.781699990620837,
      "max": 7.106800010660663
    },
    "budget_resolution": {
      "count": 24,
      "mean": 1.805045832952601,
      "p50": 1.6601999959675595,
      "p95": 2.6658999995561317,
      "min": 1.3943000085419044,
      "max": 3.2979999959934503
    },
    "proposal": {
      "count": 80,
      "mean": 0.1030787507261266,
      "p50": 0.052100003813393414,
      "p95": 0.1866999955382198,
      "min": 0.04610000178217888,
      "max": 2.2272000060183927
    }
  }
}
```
