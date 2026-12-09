# Portfolio evidence

LLM Cost Autopilot is a multi-provider gateway with policy-based routing, account-level cost evidence, and a React operations console. The implementation demonstrates how to keep a financial record across retries, fallback and verification while returning dependable execution status to callers.

## Resume candidates

- Built an asynchronous FastAPI gateway over OpenAI, Anthropic, Gemini and Ollama adapters with common response semantics and capability-gated JSON and text streaming.
- Designed an auditable, per-attempt accounting ledger with pre-dispatch budget reservations, reconciliation, and evidence for original, retry, fallback, reference, judge and escalation calls.
- Built a reproducible synthetic comparison that measured 15.04% lower accounted spend for rule routing against a fixed model on 10 financially complete pairs out of 16 requested, with 12 delivered in both arms.
- Implemented scoped tenant credentials, RBAC, distributed quota logic and durable verification workers, and validated enforcement with offline authorization, replay and interruption simulations.
- Delivered a React operations console and repeatable Python, browser, observability and container verification workflows. [Verification evidence](benchmarks.md#verification)

## Describe the measured trade-off

Start with the full fixture population. Show which requests were delivered, which answers were evaluated, and which attempts had complete charges. Then compare paired complete charges. Discuss why selective verification can use fewer calls and miss some detections, and why the adaptive policy needs broader evidence before activation. Walk through how a possible dispatch stays visible in the ledger and budget while an operator reconciles it.

Keep the portfolio statements scoped to fixtures. Omit prototype savings, field accuracy, universal model performance, live provider billing, throughput service levels, production activation and Docker or hosted CI success claims until there is separate evidence for each.

## Publication inventory

Include the package, locked manifests, front end, migrations, container and workflow definitions, sanitized demo assets and public documentation. Review the classifier, evaluation datasets and benchmark artifacts for provenance and confidentiality. Exclude environment files, credentials, keys, local databases, raw transcripts, temporary captures, machine paths and service volumes. Re-run the release and privacy gates on the reviewed commit. [Benchmark evidence](benchmarks.md) · [CI publication controls](ci-cd.md)
