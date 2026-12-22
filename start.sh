#!/usr/bin/env bash
# Start the patched DeepSeek-V4.1-Flash-1214 recipe (blocking until the service is ready).
# No parameter is required; the default action is `start`. Optional actions match
# engine/server/service.sh: start | restart | status | stop | forget.
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "$ROOT/scripts/start-1214-w5.sh" "$@"
