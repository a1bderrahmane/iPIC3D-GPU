#!/bin/bash
## Re-create sources/<version>.tar.gz from the commits listed in common.sh (EXP_COMMIT).
##   tools/make_sources.sh /path/to/iPIC3D-GPU    (any clone that has the commits)
## A version with a sources/<version>.patch (e.g. beforemk) is its commit plus that patch.
## The commit of each tarball is written to sources/<version>.commit.
set -euo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)/common.sh"
repo=${1:?usage: $0 /path/to/iPIC3D-GPU-git-clone}
src=$EXP_ROOT/sources
for v in "${!EXP_COMMIT[@]}"; do
	rm -rf "${src:?}/$v"
	if [[ -r $src/$v.patch ]]; then
		git -C "$repo" archive --prefix="$v/" "${EXP_COMMIT[$v]}" | tar -x -C "$src"
		patch -s -p1 -d "$src/$v" < "$src/$v.patch"
		tar -czf "$src/$v.tar.gz" -C "$src" "$v"
		rm -rf "${src:?}/$v"
		echo "sources/$v.tar.gz <- ${EXP_COMMIT[$v]} + sources/$v.patch"
	else
		git -C "$repo" archive --prefix="$v/" "${EXP_COMMIT[$v]}" | gzip > "$src/$v.tar.gz"
		echo "sources/$v.tar.gz <- ${EXP_COMMIT[$v]}"
	fi
	echo "${EXP_COMMIT[$v]}" > "$src/$v.commit"
done
