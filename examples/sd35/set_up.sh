#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/paths.sh"
action=${1:-sources}
if (( $# )); then shift; fi
case "$action" in
    sources) exec python3 "$suite/setup/sources.py" "$dependencies" "$ASSETS_PATH" ;;
    assets) exec python3 "$suite/setup/download_assets.py" --root "$ASSETS_PATH" "$@" ;;
    env|check)
        if [[ -d "$dependencies/phase7" ]]; then export SD35_REWARD_SOURCES=${SD35_REWARD_SOURCES:-$dependencies/phase7}; fi
        exec bash "$suite/setup/environment.sh" "$action" ;;
    all)
        for phase in sources assets env; do bash "$suite/set_up.sh" "$phase"; done ;;
    -h|--help) echo 'Usage: set_up.sh [sources | assets [download options] | env | check | all]' ;;
    *) echo "Unknown setup action: $action" >&2; exit 2 ;;
esac
