# B23 secrets

Disposable SQLite and synthetic inputs. SHA-256 `fac6fa998afd96d2a63736919cac362d345bb35823e40595df23d1f9a69146d1`.

~~~json
{
  "original_calls": 3,
  "worker_calls": 2,
  "rotation_replays": 1,
  "invalid_worker_payload_denied": 1,
  "unsafe_retirement_denied": 1,
  "retirement_ready": 1,
  "unknown_key_denied": 1,
  "wrong_purpose_denied": 1,
  "legacy_replay": true,
  "new_replay_version": "next",
  "durable": {
    "requests": 3,
    "reservations": 5,
    "attempts": 5,
    "jobs": 2
  },
  "audit": {
    "organization_bootstrapped": 1,
    "project_created": 1,
    "credential_issued": 1,
    "budget_created": 1,
    "budget_period_created": 1,
    "authentication_accepted": 4,
    "key_retirement_denied": 1,
    "key_rotation_readiness": 2,
    "replay_access": 1,
    "worker_job_finished": 1,
    "worker_payload_denied": 1
  },
  "local_ms": {
    "mounted_resolution": {
      "count": 1,
      "p50": 3.1423000036738813
    },
    "encryption": {
      "count": 24,
      "mean": 0.03101250028218298,
      "p50": 0.023600005079060793,
      "p95": 0.03819999983534217,
      "min": 0.022199994418770075,
      "max": 0.1370999962091446
    },
    "decrypt_and_version_lookup": {
      "count": 24,
      "mean": 0.03154583343227083,
      "p50": 0.027449990739114583,
      "p95": 0.044800006435252726,
      "min": 0.02510000194888562,
      "max": 0.06819999543949962
    }
  }
}
~~~
