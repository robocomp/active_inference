#!/bin/bash
set -eu
root=$(cd "$(dirname "$0")" && pwd)
export LTHM_CONFIG="$root/etc/config.toml"
while [[ ${1:-} == --db || ${1:-} == --config ]]; do
    case "$1" in
        --db) export LTHM_DB="$(realpath -m "$2")" ;;
        --config) export LTHM_CONFIG="$(realpath "$2")" ;;
    esac
    shift 2
done
if [[ ${1:-} == live ]]; then
    shift
    cd "$root"
    exec bin/lthm_agent "$LTHM_CONFIG" "$@"
fi
exec "$root/bin/lthm_cli" "$@"
