# Paths used to prepare upstream sources and experiment assets.
suite=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
repo=$(cd "$suite/../.." && pwd -P)
project=$(dirname "$repo")
export ASSETS_PATH=$(realpath -m "${ASSETS_PATH:-$project/assets}")
dependencies=$(realpath -m "${SD35_DEPENDENCIES:-$project/dependencies}")
read -r verl_revision < "$repo/.github/verl_pin.txt"
export VERL_SOURCE_PATH="${VERL_SOURCE_PATH:-$dependencies/verl-$verl_revision}"
