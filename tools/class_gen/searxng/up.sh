#!/usr/bin/env bash
# Start (or reuse) the local SearxNG; wait up to 60 s for the JSON endpoint.
set -euo pipefail
cd "$(dirname "$0")"
SECRET_FILE=.secret   # git-ignored
if [ ! -s "$SECRET_FILE" ]; then
  (umask 077; head -c 32 /dev/urandom | od -An -tx1 | tr -d ' \n' > "$SECRET_FILE")
fi
export SEARXNG_SECRET="$(cat "$SECRET_FILE")"
docker compose up -d
for _ in $(seq 1 60); do
  if curl -fsS -m 3 "http://127.0.0.1:8888/search?q=test&format=json" >/dev/null 2>&1; then
    echo "searxng ready"; exit 0
  fi
  sleep 1
done
echo "searxng did not answer within 60 s" >&2
exit 1
