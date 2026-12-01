#!/usr/bin/env bash
set -euo pipefail

exec bash "$(dirname -- "${BASH_SOURCE[0]}")/run_13b_jenga2_bingxing.sh" 2000 "$@"
