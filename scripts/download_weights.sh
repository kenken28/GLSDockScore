#!/usr/bin/env bash
# Fetch the starting weights listed in the upstream Uni-Mol Docking V2 README.
set -euo pipefail
cd "$(dirname "$0")/.."

url='https://www.dropbox.com/scl/fi/sfhrtx1tjprce18wbvmdr/unimol_docking_v2_240517.pt?rlkey=5zg7bh150kcinalrqdhzmyyoo&st=n6j0nt6c&dl=1'
sha256='b55ae2c75d4b208110fd73082da14fa7fb70b1c9575c0528cc41ab4a77b40ddb'
dest=weights/unimol_docking_v2_240517.pt

verify() {
    printf '%s  %s\n' "$sha256" "$1" | sha256sum --check -
}

if [[ -e "$dest" ]]; then
    if ! verify "$dest"; then
        echo "Unexpected file at $dest. Move it aside before retrying." >&2
        exit 1
    fi
    exit 0
fi

mkdir -p weights
tmp=$(mktemp "$dest.XXXXXX")
trap 'rm -f -- "$tmp"' EXIT
curl --fail --location --retry 2 --output "$tmp" "$url"
verify "$tmp"
mv -- "$tmp" "$dest"
echo "Saved $dest"
