#!/bin/bash
## Submit weak/strong scaling runs: one Slurm job per (setup, node count), each
## job runs every selected (version x build) on the same nodes, one after another.
##
##   ./scaling.sh --dry-run                       # preview everything
##   ./scaling.sh                                 # all setups, all node counts, all 6 binaries
##   ./scaling.sh --setups weak_1x --nodes 1-8    # a subset
##   ./scaling.sh --versions after --builds graph_no_nccl --repeats 3 --tag check
##
## Results: results/<tag>/<version>/<kind>_scaling_<build>[_2xCompute]/
##            stdout_N<n>_<jobid>_r<k>, stderr_N<n>_<jobid>_r<k>,
##            N<n>/<jobid>_r<k>/  (per-rank solver timing CSVs, run_info.txt)
## Plots:   python3 analysis/plot_all.py results/<tag>
set -euo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/common.sh"
source "$EXP_ROOT/tools/submit_lib.sh"

DEF_SETUPS=$(IFS=,; echo "${EXP_SETUPS[*]}") DEF_REPEATS=1 DEF_TAG=$EXP_DEFAULT_TAG OUT_KIND=results
usage() { sed -n 's/^## \{0,1\}//p' "$0"; echo "Options:"; usage_common; echo "  --minutes-per-run M  time budget per run (default 8; hard cap 2x)"; }
parse_common "$@"
per_run=8
set -- "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"
while (( $# > 0 )); do
	case $1 in --minutes-per-run) per_run=$2; shift ;; *) echo "unknown option $1" >&2; usage >&2; exit 2 ;; esac
	shift
done

mapfile -t pairs < <(variant_pairs)
outroot="$EXP_ROOT/results/$OPT_TAG"
(( OPT_DRY )) || mkdir -p "$outroot"
count=0
for setup in $(exp_split_list "$OPT_SETUPS"); do
	kind=${setup%_*}
	while IFS= read -r input; do
		[[ $(basename "$input") =~ ^GEM${kind}N([0-9]+)\.inp$ ]] || continue
		n=${BASH_REMATCH[1]}
		node_selected "$n" || continue
		submit_job scaling "$outroot" "$input" "$n" "$per_run" "${pairs[@]}"
		count=$((count + 1))
	done < <(printf '%s\n' "$EXP_ROOT/inputs/$setup"/GEM*.inp | sort -V)
done
echo "$count job(s); results in $outroot"
