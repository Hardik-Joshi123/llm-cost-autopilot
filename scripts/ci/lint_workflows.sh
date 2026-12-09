#!/usr/bin/env bash
set -euo pipefail
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
name=actionlint_1.7.11_linux_amd64.tar.gz
curl --fail --silent --show-error --location --max-time 45 \
  "https://github.com/rhysd/actionlint/releases/download/v1.7.11/$name" --output "$work/$name"
(cd "$work" && printf '%s  %s\n' '900919a84f2229bac68ca9cd4103ea297abc35e9689ebb842c6e34a3d1b01b0a' "$name" | sha256sum --check --status)
tar -xzf "$work/$name" -C "$work" actionlint
"$work/actionlint" .github/workflows/*.yml
while IFS= read -r file; do bash -n "$file"; done < <(find scripts/ci -name '*.sh' -type f | sort)
