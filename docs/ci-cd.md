# CI and controlled releases

The workflows use GitHub-hosted Ubuntu 24.04 on amd64, Python 3.11.18 and Node 22.23.2. The repository's existing main and master filters remain enabled in CI. If the actual default branch uses another name, set the two branch filters to that branch in ci.yml. Workflow-level permissions are contents read. The release publication job alone can write packages.

| Workflow | Entry points | Required chain |
| --- | --- | --- |
| CI | Pull requests and pushes for main/master, manual dispatch, reusable call | Backend, frontend and workflow lint run independently. Required CI accepts all three |
| Deployment verification | Manual dispatch or reusable call | CI, container integration/security and protected workloads all feed Required deployment verification |
| Publish verified images | Manual dispatch on a protected semantic version tag | Identity, deployment verification, release gate, then protected GHCR publication |

CI cancels superseded pull-request runs. Publication runs serialize per repository and are never canceled automatically. Mandatory jobs have explicit time limits and accept only successful results. Broad MyPy has a bounded separate diagnostic whose result is visible in the protected evidence. Dependency and browser caches are disabled, including for fork pull requests. Node uses the checked-in lockfile. Python installs the B26 production lock and builds the package wheel. For the complete offline suite, the separate CI requirements use Protobuf 6.33.6 because Streamlit requires Protobuf below 7. The production lock still supplies Protobuf 7.36.2 for runtime and image checks.

## Run verification on GitHub

1. Place the reviewed files in the intended GitHub repository through your normal version-control process. Confirm GitHub Actions and GitHub-hosted Linux runners are enabled.
2. Open Actions and run CI on the default branch. Once the workflow has reported its check names, require the Required CI check in the default-branch ruleset and require review before merge. Require review for the workflow definitions, CI tooling and deployment fixtures. Run the deployment workflow from the default branch before considering a release.
3. Open Actions and run Deployment verification to build both images and test the disposable topology. A successful run records PostgreSQL ownership and migration, Redis Lua, the independent Celery worker, HTTPS and SSE, scoped replay, monitoring and archive restoration. Download the evidence artifacts from that run. Container and npm advisory scans reject high or critical findings and scanner failures. Findings require review before release.
4. Keep release workflows restricted to trusted commits. Protect the release-tag namespace, and create a GitHub environment named ghcr-release with required reviewers and release-tag restrictions. Set the environment variable GHCR_PUBLICATION_ENABLED to true after approving the registry and policies. Enable package publication for the repository in the organization settings. Verification requires no repository variables or production secret files.

Typical authorized operator commands after the repository is configured:

```sh
gh workflow run ci.yml --ref main
gh workflow run integration.yml --ref main
gh run list --workflow integration.yml
gh run watch <run-id>
gh run download <run-id>
```

Replace main with the intended reviewed branch. The deployment workflow uses generated files under the runner's temporary directory and a project with a fresh random suffix. Cleanup targets that project. The test Compose overlay isolates provider egress and mounts the test fixture at runtime, preserving the production image. Responses travel through the actual OpenAI SDK and adapter using a local HTTPX mock transport. All other provider credentials are absent. Redis invocation counts are reconciled with Prometheus observations and SQL evidence. Operator credentials, raw logs, backup archives and browser recordings stay outside artifacts.

## Publish a reviewed release

Use an existing protected tag in the form vMAJOR.MINOR.PATCH pointing to a reviewed commit on the default branch. Dispatch Publish verified images with both the ref and version set to that tag, then approve the ghcr-release job through the configured reviewer policy.

```sh
gh workflow run release.yml --ref v1.2.3 -f version=v1.2.3
```

The release workflow reruns all mandatory verification for the tagged commit. It transfers the exact verified image archive, verifies the commit, archive checksum and both local image IDs on the publication runner, and uploads to ghcr.io/OWNER/REPOSITORY/backend and ghcr.io/OWNER/REPOSITORY/web. Candidate SHA tags are published before version tags. A successful artifact records both registry digests, the source commit, workflow identifier and SPDX SBOMs. Version-tag updates span two registry operations, so consumers use only the digest pair from a completed publication artifact. Repository tag policy and environment reviewers supply mutability and authorization controls. If a publication run has to be repeated after verification, rerun the whole workflow to produce a matching attempt artifact.

Use the reviewed digest pair with the separately authorized B26 deployment procedure. API, worker and migrator must share the same backend digest. For rollback, select the previous completed digest pair, check schema compatibility and keyring continuity, then use the B26 runbook. Keep PostgreSQL data, replay identity and financial history intact. A schema rollback or restore is a separate operator procedure.

[Deployment and recovery runbook](deployment.md) · [GitHub secure workflow usage](https://docs.github.com/en/actions/reference/security/secure-use) · [GitHub deployment environments](https://docs.github.com/en/actions/concepts/workflows-and-actions/deployment-environments)
