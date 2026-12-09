#!/usr/bin/env bash
set -euo pipefail
mode=${1:?Choose runtime or test}
case "$mode" in runtime|test) ;; *) exit 2 ;; esac
python -m pip --disable-pip-version-check install \
  -r deploy/docker/requirements-prod.txt -r deploy/docker/requirements-build.txt
wheel_dir=$(mktemp -d)
trap 'rm -rf -- "$wheel_dir"' EXIT
python -m pip --disable-pip-version-check wheel --no-deps --no-build-isolation --wheel-dir "$wheel_dir" .
wheels=("$wheel_dir"/*.whl)
[[ ${#wheels[@]} == 1 && -f "${wheels[0]}" ]]
if [[ "$mode" == test ]]; then
  # Streamlit's dev-only Protobuf ceiling is below the deployed runtime pin.
  grep -v '^protobuf==' deploy/docker/requirements-prod.txt > "$wheel_dir/test-runtime.txt"
  python -m pip --disable-pip-version-check install -c "$wheel_dir/test-runtime.txt" -c constraints.txt \
    -r deploy/ci/requirements-verification.txt "${wheels[0]}[dev]"
else
  python -m pip --disable-pip-version-check install --no-index --no-deps "${wheels[0]}"
fi
python -m pip check
