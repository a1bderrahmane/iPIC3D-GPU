#!/bin/bash
## Re-create sources/<version>.tar.gz from the commits listed in common.sh.
##   tools/make_sources.sh /path/to/iPIC3D-GPU    (any clone that has the commits)
## Commit the tarballs' origin is printed into sources/<version>.commit.
set -euo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)/common.sh"
repo=${1:?usage: $0 /path/to/iPIC3D-GPU-git-clone}
for v in "${EXP_VERSIONS[@]}"; do
	git -C "$repo" archive --prefix="$v/" "${EXP_COMMIT[$v]}" | gzip > "$EXP_ROOT/sources/$v.tar.gz"
	echo "${EXP_COMMIT[$v]}" > "$EXP_ROOT/sources/$v.commit"
	rm -rf "$EXP_ROOT/sources/$v"
	echo "sources/$v.tar.gz <- ${EXP_COMMIT[$v]}"
done
