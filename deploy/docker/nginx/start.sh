#!/bin/sh
set -eu
mode=${1:-local}
case "$mode" in
    tls)
        if ! printf '%s\n' "${AUTOPILOT_PUBLIC_HOST:-}" | grep -Eq '^([a-zA-Z0-9]([a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?\.)+[a-zA-Z]([a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?$'; then
            echo 'A valid operator HTTPS hostname is required.' >&2
            exit 1
        fi
        printf 'set $autopilot_public_host %s;\n' "$AUTOPILOT_PUBLIC_HOST" > /tmp/autopilot-redirect.conf
        ;;
    local) ;;
    *) exit 1 ;;
esac
sed "s@/etc/nginx/autopilot/listeners/\*.conf@/etc/nginx/autopilot/${mode}-server.conf@" \
    /etc/nginx/autopilot/http.conf > /tmp/autopilot-nginx.conf
exec nginx -c /tmp/autopilot-nginx.conf -g 'daemon off;'
