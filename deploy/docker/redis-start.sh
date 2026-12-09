#!/bin/sh
set -eu
if ! password=$(cat /run/secrets/redis_password 2>/dev/null); then
    echo 'Redis password file is unavailable.' >&2
    exit 1
fi
case "$password" in
    ''|*[!a-fA-F0-9]*) echo 'A generated hexadecimal Redis password is required.' >&2; exit 1 ;;
esac
if [ "${#password}" -lt 64 ] || [ "${#password}" -gt 128 ]; then
    echo 'A generated hexadecimal Redis password is required.' >&2
    exit 1
fi
limit=${AUTOPILOT_REDIS_MAXMEMORY_MB:-128}
case "$limit" in
    ''|*[!0-9]*) exit 1 ;;
esac
[ "${#limit}" -le 3 ] && [ "$limit" -ge 64 ] && [ "$limit" -le 192 ] || exit 1
umask 077
cat > /tmp/autopilot-redis.conf <<EOF
port 6379
bind 0.0.0.0
protected-mode yes
dir /data
requirepass $password
appendonly yes
appendfsync everysec
maxmemory ${limit}mb
maxmemory-policy noeviction
save ""
EOF
exec redis-server /tmp/autopilot-redis.conf
