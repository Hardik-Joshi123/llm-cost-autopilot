# Immutable evaluation references

- `b26-protected/` contains the accepted 41-command manifest and its referenced artifact bytes. Historical path fields identify the original local output location. The rerunner resolves those paths against this folder and verifies their SHA-256 digests.
- `b07/run.json` is the original synthetic B07 reference used to check that the real prediction loader rejects benchmark evidence.
- `b09/evaluation.json` is the accepted classifier evaluation used to confirm parity on the original held-out groups.

From the repository root, use `python -B -m scripts.ci.protected --validate-only` to check every pinned artifact. Use a fresh output directory for [new runs](../../docs/final-evaluation.md).
