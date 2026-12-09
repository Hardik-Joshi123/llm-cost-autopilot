# Benchmark evidence

The December 2026 final evaluation used synthetic workloads, mock SDKs and scripted labels. All dollar values are fixture calculations. Paired cost figures use the same requests with complete ledger charges in both arms. Unpriced attempts stay visible as unknown and are excluded from matched totals.

| Comparison | Baseline | Candidate | Evidence population |
|---|---:|---:|---|
| Fixed model → legacy routing | USD 0.004674 | USD 0.003971 | 10 of 16 financially complete pairs. Both delivered 12 answers |
| Fixed model → intelligent cost-first | USD 0.004674 | USD 0.004347 | Same 10 pairs. The intelligent arm cost 9.47% more than legacy routing |
| All-applicable → selective verification | 63 total calls | 34 total calls | 21 requests per arm. Additional verification calls fell from 42 to 13, a 69.05% reduction |
| Matched verification-workflow charges | USD 0.008366 | USD 0.004568 | 20 of 21 complete pairs, a 45.40% reduction. Detection fell from 5/6 to 4/6 labeled incorrect answers |
| Original-only → conditional recovery | 1/10 known correct | 6/10 known correct | Four paired improvements and one newly evaluable case. Matched spend rose from USD 0.000884 to USD 0.004744 |
| Static → adaptive routing | USD 0.00674, 24/30 correct | USD 0.00576, 23/30 correct | 28 of 30 complete simulated pairs. Zero SDK calls |

The authenticated local load run completed 240 measured operations, with 146 answer deliveries and 94 analytics reads. The answers included 52 completed streams. At concurrency five the unary path returned 9.62 answers/s and median latency was 295.43 ms. This was in-process ASGI on a Windows 11 Intel Core i3-1115G4 with migrated SQLite, mock SDKs, simulated quota state and 20 samples per load cell.

## Verification

B28 independently ran 1,608 offline backend tests in each source and installed-package suite, with seven live-service deselections. Eight Vitest and four Playwright cases passed. All 41 protected commands ran successfully. Forty compared non-timing projections matched, and a dataset validator passed by exit status. All eight observability workloads passed. The checked-in monitoring definitions contain five Grafana dashboards, 29 panels and six alerts.

The accepted [41-command manifest](../benchmarks/reference/b26-protected/manifest.json) retains the original commands and hashes. The [B07 run](../benchmarks/reference/b07/run.json) remains the negative fixture for the real prediction-evidence loader, and the [B09 projection](../benchmarks/reference/b09/evaluation.json) anchors the classifier replay. The historical B26 fixture outputs are copied byte-for-byte. The runner resolves the original manifest paths into the published reference directory, writes new results separately, and compares the same non-timing fields. [Reference inventory](../benchmarks/reference/README.md) · [Reproduction](final-evaluation.md)

## Acceptance boundaries

The benchmark exercises application routing, accounting, verification and access controls. It supplies no provider invoice, independent model-quality evidence or production capacity measurement. Broad MyPy, live PostgreSQL and Redis, independent Celery, image scans, deployed Nginx/TLS, monitored service and restore acceptance, and real Ollama inference require separate evidence. [Deployment prerequisites](deployment.md)
