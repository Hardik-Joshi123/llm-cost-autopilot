#!/usr/bin/env bash
set -euo pipefail
if [[ "${GHCR_PUBLICATION_ENABLED:-}" != true ]]; then
  printf '%s\n' 'GHCR publication is disabled by the operator.' >&2
  exit 1
fi
[[ "$GITHUB_EVENT_NAME" == workflow_dispatch && "$GITHUB_REF" == "refs/tags/$RELEASE_VERSION" ]]
[[ "$RELEASE_VERSION" =~ ^v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$ ]]
[[ "$GITHUB_SHA" =~ ^[0-9a-f]{40}$ ]]
bundle="$RUNNER_TEMP/autopilot-release"
evidence="$PWD/ci-evidence/publication"
mkdir -p "$evidence"
(cd "$bundle" && sha256sum --check --strict --status SHA256SUMS)
[[ "$(< "$bundle/source-commit")" == "$GITHUB_SHA" ]]
docker image load --input "$bundle/verified-images.tar.gz"
export DOCKER_CONFIG
DOCKER_CONFIG=$(mktemp -d "$RUNNER_TEMP/autopilot-registry.XXXXXXXX")
trap 'rm -rf -- "$DOCKER_CONFIG"' EXIT
printf '%s' "$GHCR_TOKEN" | docker login ghcr.io --username "$GITHUB_ACTOR" --password-stdin
unset GHCR_TOKEN

repository="ghcr.io/${GITHUB_REPOSITORY,,}"
for role in backend web; do
  image="llm-cost-autopilot/$role:b27-check"
  original=$(docker image inspect --format '{{.Id}}' "$image")
  expected=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["id"])' "$bundle/$role-image.json")
  [[ "$original" == "$expected" ]]
done

for role in backend web; do
  target="$repository/$role"
  candidate="$target:sha-$GITHUB_SHA"
  docker image tag "llm-cost-autopilot/$role:b27-check" "$candidate"
  docker image push "$candidate"
  digest=$(docker buildx imagetools inspect --format '{{json .Manifest}}' "$candidate" |
    python3 -c 'import json,re,sys; d=json.load(sys.stdin)["digest"]; assert re.fullmatch("sha256:[0-9a-f]{64}", d); print(d)')
  printf '%s@%s\n' "$target" "$digest" > "$DOCKER_CONFIG/$role-digest"
done
# Candidate pushes establish repository access on first publication.
# Check both version tags before changing either.
for role in backend web; do
  target="$repository/$role"
  if docker buildx imagetools inspect "$target:$RELEASE_VERSION" > "$DOCKER_CONFIG/lookup" 2>&1; then
    printf '%s\n' "Release version already exists for $role." >&2
    exit 1
  fi
  if ! grep -Eqi 'manifest unknown|not found' "$DOCKER_CONFIG/lookup"; then
    printf '%s\n' "Could not verify the release version is unused for $role." >&2
    exit 1
  fi
done
for role in backend web; do
  docker buildx imagetools create --prefer-index=false --tag "$repository/$role:$RELEASE_VERSION" "$(< "$DOCKER_CONFIG/$role-digest")"
  actual=$(docker buildx imagetools inspect --format '{{json .Manifest}}' "$repository/$role:$RELEASE_VERSION" |
    python3 -c 'import json,sys; print(json.load(sys.stdin)["digest"])')
  [[ "$repository/$role@$actual" == "$(< "$DOCKER_CONFIG/$role-digest")" ]]
done

python3 - "$DOCKER_CONFIG" "$evidence" <<'PY'
import json, os, sys
from pathlib import Path
temporary, evidence = map(Path, sys.argv[1:])
data = {"version": os.environ["RELEASE_VERSION"], "commit": os.environ["GITHUB_SHA"],
        "workflow_run_id": os.environ["GITHUB_RUN_ID"], "workflow_run_attempt": os.environ["GITHUB_RUN_ATTEMPT"],
        "images": {role: (temporary / f"{role}-digest").read_text().strip() for role in ("backend", "web")}}
(evidence / "published.json").write_text(json.dumps(data, indent=2) + "\n")
PY
cp -- "$bundle/"*.spdx.json "$evidence/"
