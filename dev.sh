#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
if (( $# == 0 )); then
    set -- bash -i
fi
exec uv run --locked --extra io "$@"
