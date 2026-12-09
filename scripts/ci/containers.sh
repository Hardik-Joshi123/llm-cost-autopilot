#!/usr/bin/env bash
set -euo pipefail
[[ "${GITHUB_ACTIONS:-}" == true && -n "${RUNNER_TEMP:-}" ]]
unset DOCKER_HOST DOCKER_CONTEXT DOCKER_CERT_PATH DOCKER_TLS_VERIFY
export DOCKER_BUILDKIT=1
evidence="$PWD/ci-evidence/containers"
mkdir -p "$evidence"
work=$(mktemp -d "$RUNNER_TEMP/autopilot-containers.XXXXXXXX")
root_canary=$(mktemp "$PWD/.env.b27-ci.XXXXXXXX")
frontend_canary=$(mktemp "$PWD/frontend/src/.env.b27-ci.XXXXXXXX")
backend_canary=$(mktemp "$PWD/src/llm_cost_router/.env.b27-ci.XXXXXXXX")
cleanup() {
  rm -f -- "$root_canary" "$frontend_canary" "$backend_canary"
  rm -rf -- "$work"
}
trap cleanup EXIT
python -c 'import secrets; print("b27-ci-canary-" + secrets.token_hex(32))' > "$root_canary"
cp -- "$root_canary" "$frontend_canary"
cp -- "$root_canary" "$backend_canary"
mkdir -p "$work/archives"
source_label="$GITHUB_SERVER_URL/$GITHUB_REPOSITORY"
trivy=ghcr.io/aquasecurity/trivy:0.77.0@sha256:6c905f47039ccead7e05e9c452b9a880e02d5a410d7eb6b70fa71fd9f7f54a36
syft=anchore/syft:v1.57.2@sha256:e97e20b6e6d1699c60296b66ab337941724f9bd06ac279d893eda89601fc4b2a

for role in backend web; do
  case "$role" in
    backend) dockerfile=deploy/docker/backend.Dockerfile ;;
    web) dockerfile=deploy/docker/frontend.Dockerfile ;;
  esac
  tag="llm-cost-autopilot/$role:b27-check"
  stage="llm-cost-autopilot/$role:b27-builder"
  docker build --target builder --file "$dockerfile" --tag "$stage" .
  docker image save --output "$work/builder.tar" "$stage"
  python -m scripts.ci.image_scan "$work/builder.tar" "$root_canary"
  rm -f -- "$work/builder.tar"
  docker build --file "$dockerfile" --tag "$tag" --label "org.opencontainers.image.source=$source_label" \
    --label "org.opencontainers.image.revision=$GITHUB_SHA" .
  docker image save --output "$work/archives/$role.tar" "$tag"
  python -m scripts.ci.image_scan "$work/archives/$role.tar" "$root_canary"
  docker image inspect --format '{"id":{{json .Id}},"size":{{.Size}},"user":{{json .Config.User}},"entrypoint":{{json .Config.Entrypoint}},"command":{{json .Config.Cmd}}}' \
    "$tag" > "$evidence/$role-image.json"
done
rm -f -- "$root_canary" "$frontend_canary" "$backend_canary"

docker run --rm --network none llm-cost-autopilot/backend:b27-check \
  python -c 'import os,sys; assert os.getuid()==os.getgid()==10001 and sys.version_info[:3]==(3,11,18)'
docker run --rm --network none llm-cost-autopilot/backend:b27-check python -m pip check
docker run --rm --network none -v "$PWD/scripts/ci/package_smoke.py:/ci-package.py:ro" \
  llm-cost-autopilot/backend:b27-check python -I /ci-package.py
docker run --rm --network none --entrypoint /bin/sh llm-cost-autopilot/web:b27-check -ec '
  test "$(id -u):$(id -g)" = "101:101"
  test -s /usr/share/nginx/html/index.html
  sed "s@/etc/nginx/autopilot/listeners/\*.conf@/etc/nginx/autopilot/local-server.conf@" /etc/nginx/autopilot/http.conf >/tmp/nginx-check.conf
  nginx -t -c /tmp/nginx-check.conf
'
python -m scripts.ci.stack live --output "$evidence"

fail=0
for role in backend web; do
  result=0
  docker run --rm -v "$work/archives:/scan:ro" -v "$evidence:/out" "$trivy" \
    image --input "/scan/$role.tar" --scanners vuln --severity HIGH,CRITICAL --exit-code 7 \
    --timeout 8m --format json --output "/out/$role-vulnerabilities.json" --quiet || result=$?
  case "$result" in
    0) disposition=passed ;;
    7) disposition=findings; fail=1 ;;
    *) disposition=scanner-error; fail=1 ;;
  esac
  printf '{"exit":%d,"disposition":"%s"}\n' "$result" "$disposition" > "$evidence/$role-scan-status.json"
  docker run --rm --network none -v "$work/archives:/scan:ro" "$syft" scan "docker-archive:/scan/$role.tar" \
    -o spdx-json > "$evidence/$role.spdx.json"
done
python -c 'from pathlib import Path; from scripts.ci.check import scan; scan(Path("ci-evidence/containers"))'
(( fail == 0 ))

if [[ "${B27_RELEASE_BUNDLE:-false}" == true ]]; then
  bundle="$RUNNER_TEMP/autopilot-release"
  mkdir -- "$bundle"
  docker image save llm-cost-autopilot/backend:b27-check llm-cost-autopilot/web:b27-check |
    gzip -1 > "$bundle/verified-images.tar.gz"
  printf '%s\n' "$GITHUB_SHA" > "$bundle/source-commit"
  cp -- "$evidence/"*-image.json "$evidence/"*.spdx.json "$bundle/"
  (cd "$bundle" && sha256sum -- verified-images.tar.gz source-commit ./*-image.json ./*.spdx.json > SHA256SUMS)
fi
