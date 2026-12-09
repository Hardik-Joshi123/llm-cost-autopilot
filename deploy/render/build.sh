#!/usr/bin/env bash
set -euo pipefail

bash scripts/ci/bootstrap.sh runtime
npm --prefix frontend ci --no-audit --no-fund
VITE_PUBLIC_DEMO=false npm --prefix frontend run build
