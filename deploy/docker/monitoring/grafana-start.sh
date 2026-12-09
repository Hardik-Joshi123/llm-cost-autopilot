#!/bin/sh
set -eu
if ! password=$(cat "$GF_SECURITY_ADMIN_PASSWORD__FILE" 2>/dev/null); then
    echo 'Grafana requires a mounted operator password.' >&2
    exit 1
fi
case "$password" in
    ''|*[!a-fA-F0-9]*) echo 'Use a generated hexadecimal Grafana administrator password.' >&2; exit 1 ;;
esac
if [ "${#password}" -lt 64 ] || [ "${#password}" -gt 128 ]; then
    echo 'Use a generated hexadecimal Grafana administrator password.' >&2
    exit 1
fi
unset password
exec /run.sh
