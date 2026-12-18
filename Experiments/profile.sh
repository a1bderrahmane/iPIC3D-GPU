#!/bin/bash
## Profile selected runs with rocprofv3 and write Perfetto traces (.pftrace).
## One Slurm job per (setup, node count); every selected (version x build) is
## profiled in that job, with fewer cycles than the scaling runs.
##
##   ./profile.sh --dry-run
##   ./profile.sh                                      # weak_1x, 1 node, all 6 binaries, rank 0
##   ./profile.sh --setups weak_1x,weak_2x --nodes 1,4 --ranks 0,1
##   ./profile.sh --versions after --builds graph_nccl --nodes 4 --level full
##
## Output: profiles/<tag>/<setup>/N<n>/<version>_<build>/trace/rank<r>_results.pftrace
##         (+ rank<r>_kernel_stats.csv etc.).  Index: python3 tools/list_profiles.py
## View:   open the .pftrace in https://ui.perfetto.dev (the file stays local:
##         the UI runs in your browser). Traces > ~1 GB: see README.
set -euo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/common.sh"
source "$EXP_ROOT/tools/submit_lib.sh"

DEF_SETUPS=weak_1x DEF_REPEATS=1 DEF_TAG=$EXP_DEFAULT_TAG OUT_KIND=profiles
usage() {
	sed -n 's/^## \{0,1\}//p' "$0"; echo "Options:"; usage_common
	cat <<EOF
  --cycles N        cycles per profiled run                         (default 20)
  --ranks LIST      ranks to trace: comma list or "all"             (default 0)
  --level L         kernels: kernel + memcpy + ROCTx markers        (default)
                    pmc:     hardware counters (EXP_PMC_COUNTERS) for kernels matching EXP_PMC_KERNEL
                    full:    + HIP runtime API (+ RCCL for *_nccl builds); bigger traces
EOF
}
parse_common "$@"
[[ -z $OPT_NODES ]] && OPT_NODES=1
cycles=20 ranks=0 level=kernels
set -- "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"
while (( $# > 0 )); do
	case $1 in
		--cycles) cycles=$2; shift ;;
		--ranks)  ranks=$2; shift ;;
		--level)  level=$2; shift ;;
		*) echo "unknown option $1" >&2; usage >&2; exit 2 ;;
	esac
	shift
done

case $EXP_PROFILER:$level in
	rocprofv3:kernels) args="--kernel-trace --memory-copy-trace --marker-trace --stats --output-format pftrace csv" ;;
	rocprofv3:full)    args="--kernel-trace --memory-copy-trace --marker-trace --hip-runtime-trace --stats --output-format pftrace csv" ;;
	# Hardware counters for selected kernels only. Counter collection serializes
	# kernel dispatches, so kernel durations from these runs are not representative.
	rocprofv3:pmc)     args="--kernel-include-regex ${EXP_PMC_KERNEL:-cellAwareMoment} --pmc ${EXP_PMC_COUNTERS:-SQ_WAVES SQ_INSTS_VALU SQ_INSTS_LDS SQ_INSTS_VMEM_WR} --output-format csv" ;;
	nsys:*)            args="--trace=cuda,nvtx,mpi --force-overwrite=true" ;;
	*) echo "unknown --level $level for profiler $EXP_PROFILER" >&2; exit 2 ;;
esac
export EXP_PROFILE_ARGS="$args" EXP_PROFILE_RANKS="$ranks" EXP_PROFILER

mapfile -t pairs < <(variant_pairs)
outroot="$EXP_ROOT/profiles/$OPT_TAG"
count=0
for setup in $(exp_split_list "$OPT_SETUPS"); do
	kind=${setup%_*}
	while IFS= read -r input; do
		[[ $(basename "$input") =~ ^GEM${kind}N([0-9]+)\.inp$ ]] || continue
		n=${BASH_REMATCH[1]}
		node_selected "$n" || continue
		# copy of the input with fewer cycles; the folder name keeps the setup name
		pin="$outroot/inputs/$setup/$(basename "$input")"
		mkdir -p "$(dirname "$pin")"
		sed -E "s/^([[:space:]]*ncycles[[:space:]]*=[[:space:]]*)[0-9]+/\1${cycles}/" "$input" > "$pin"
		submit_job profile "$outroot" "$pin" "$n" 8 "${pairs[@]}"
		count=$((count + 1))
	done < <(printf '%s\n' "$EXP_ROOT/inputs/$setup"/GEM*.inp | sort -V)
done
echo "$count job(s); profiles in $outroot  (level=$level, ranks=$ranks, cycles=$cycles)"
