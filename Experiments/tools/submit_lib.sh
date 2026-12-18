# Option parsing and job submission shared by scaling.sh and profile.sh. Sourced.

usage_common() {
	cat <<EOF
  --setups LIST     comma list from: ${EXP_SETUPS[*]}           (default: $DEF_SETUPS)
  --nodes LIST      comma list of node counts, or MIN-MAX           (default: every input)
  --versions LIST   comma list from: ${EXP_VERSIONS[*]}             (default: all)
  --builds LIST     comma list from: ${EXP_BUILDS[*]} (default: all)
  --repeats N       runs of each variant per job                    (default: $DEF_REPEATS)
  --tag NAME        output folder name under $OUT_KIND/             (default: $DEF_TAG)
  --time HH:MM:SS   Slurm time limit per job                        (default: estimated)
  --exclude NODES   sbatch --exclude
  --dry-run         print the sbatch commands, submit nothing
  Machine: EXP_MACHINE=$EXP_MACHINE  account=$EXP_ACCOUNT  partition=$EXP_PARTITION
  Overlap: EXP_OVERLAP=$EXP_OVERLAP (set EXP_OVERLAP=OFF for the no-overlap builds)
EOF
}

parse_common() {
	OPT_SETUPS=$DEF_SETUPS OPT_NODES="" OPT_VERSIONS=$(IFS=,; echo "${EXP_VERSIONS[*]}")
	OPT_BUILDS=$(IFS=,; echo "${EXP_BUILDS[*]}") OPT_REPEATS=$DEF_REPEATS OPT_TAG=$DEF_TAG
	OPT_TIME="" OPT_EXCLUDE="" OPT_DRY=0
	EXTRA_ARGS=()
	while (( $# > 0 )); do
		case $1 in
			--setups)   OPT_SETUPS=$2; shift ;;
			--nodes)    OPT_NODES=$2; shift ;;
			--versions) OPT_VERSIONS=$2; shift ;;
			--builds)   OPT_BUILDS=$2; shift ;;
			--repeats)  OPT_REPEATS=$2; shift ;;
			--tag)      OPT_TAG=$2; shift ;;
			--time)     OPT_TIME=$2; shift ;;
			--exclude|-x) OPT_EXCLUDE=$2; shift ;;
			--dry-run)  OPT_DRY=1 ;;
			-h|--help)  usage; exit 0 ;;
			*)          EXTRA_ARGS+=("$1") ;;
		esac
		shift
	done
	local x
	for x in $(exp_split_list "$OPT_SETUPS"); do [[ " ${EXP_SETUPS[*]} " == *" $x "* ]] || { echo "unknown setup $x" >&2; exit 2; }; done
	for x in $(exp_split_list "$OPT_VERSIONS"); do [[ -n ${EXP_COMMIT[$x]:-} ]] || { echo "unknown version $x" >&2; exit 2; }; done
	for x in $(exp_split_list "$OPT_BUILDS"); do [[ -n ${EXP_BUILD_FLAGS[$x]:-} ]] || { echo "unknown build $x" >&2; exit 2; }; done
	[[ $OPT_TAG =~ ^[A-Za-z0-9_.-]+$ ]] || { echo "bad --tag" >&2; exit 2; }
}

node_selected() {   # n
	local n=$1 spec=$OPT_NODES
	# machine limit (e.g. Dardel has ~60 GPU nodes): node counts above EXP_MAX_NODES are skipped
	if [[ -n ${EXP_MAX_NODES:-} ]] && (( n > EXP_MAX_NODES )); then return 1; fi
	[[ -z $spec ]] && return 0
	if [[ $spec =~ ^([0-9]+)-([0-9]+)$ ]]; then
		(( n >= BASH_REMATCH[1] && n <= BASH_REMATCH[2] )); return
	fi
	[[ ",$spec," == *",$n,"* ]]
}

variant_pairs() {   # prints version:build for the selection, checks executables
	local v b exe
	for v in $(exp_split_list "$OPT_VERSIONS"); do
		for b in $(exp_split_list "$OPT_BUILDS"); do
			exe=$(exp_executable "$v" "$b")
			[[ -x $exe ]] || echo "warning: $exe not built yet (./build.sh $v $b)" >&2
			echo "$v:$b"
		done
	done
}

input_ranks() {   # XLEN*YLEN*ZLEN of an input
	awk -F'[=#]' '/^[ \t]*(XLEN|YLEN|ZLEN)[ \t]*=/{p*=$2+0;c++} END{if(c!=3)exit 1; print p}' p=1 "$1"
}

# submit_job MODE OUTROOT INPUT NODES MINUTES_PER_RUN pairs...
submit_job() {
	local mode=$1 outroot=$2 input=$3 nodes=$4 per_run=$5; shift 5
	local pairs=("$@") ranks setup
	ranks=$(input_ranks "$input") || { echo "cannot read rank grid of $input" >&2; return 1; }
	if (( ranks != nodes * EXP_RANKS_PER_NODE )); then
		echo "$input: $ranks ranks but N=$nodes x $EXP_RANKS_PER_NODE per node; regenerate inputs with --ranks-per-node $EXP_RANKS_PER_NODE" >&2
		return 1
	fi
	setup=$(basename "$(dirname "$input")")
	local total=$(( ${#pairs[@]} * OPT_REPEATS * per_run + 10 ))
	local tlimit=${OPT_TIME:-$(printf '%02d:%02d:00' $((total / 60)) $((total % 60)))}
	mkdir -p "$outroot/jobs"
	local cmd=(sbatch --parsable
		--account="$EXP_ACCOUNT" --partition="$EXP_PARTITION"
		--nodes="$nodes" --ntasks-per-node="$EXP_RANKS_PER_NODE"
		--gpus-per-node="$EXP_GPUS_PER_NODE" --cpus-per-task="$EXP_CPUS_PER_TASK"
		--time="$tlimit" --job-name="${mode:0:4}-${setup}-N${nodes}"
		--output="$outroot/jobs/${setup}_N${nodes}_%j.log"
		--export=ALL,EXP_ROOT="$EXP_ROOT",EXP_MACHINE="$EXP_MACHINE",EXP_OVERLAP="$EXP_OVERLAP",EXP_RUN_MINUTES="$((per_run * 2))")
	# shellcheck disable=SC2206
	[[ -n $EXP_SBATCH_EXTRA ]] && cmd+=($EXP_SBATCH_EXTRA)
	[[ -n $OPT_EXCLUDE ]] && cmd+=(--exclude="$OPT_EXCLUDE")
	cmd+=("$EXP_ROOT/tools/job.sh" "$mode" "$outroot" "$input" "$OPT_REPEATS" "${pairs[@]}")
	if (( OPT_DRY )); then
		printf 'DRY RUN:'; printf ' %q' "${cmd[@]}"; printf '\n'
	else
		local id; id=$("${cmd[@]}") || return 1
		printf '%-10s %-10s N=%-3s %-9s %s variants\n' "$id" "$setup" "$nodes" "$tlimit" "${#pairs[@]}"
		echo "$id $mode $setup $nodes $(date -Iseconds)" >> "$outroot/jobs/submitted.txt"
	fi
}
