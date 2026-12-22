#!/usr/bin/env bash
# Stop the patched DeepSeek-V4.1-Flash-1214 recipe.
# No parameter is required; `--forget` is passed through to service.sh.
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "$ROOT/scripts/stop-1214.sh" "$@"
