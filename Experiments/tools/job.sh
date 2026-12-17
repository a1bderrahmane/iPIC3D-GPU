#!/bin/bash
# Body of every Slurm job submitted by scaling.sh and profile.sh (not run by hand).
# Runs one input on the allocated nodes for a list of executables, one after the
# other inside the same allocation, so all variants see the same nodes.
#
#   job.sh MODE OUTROOT INPUT REPEATS VERSION:BUILD [VERSION:BUILD ...]
#     MODE     scaling | profile
#     OUTROOT  scaling: results/<tag>   profile: profiles/<tag>
set -uo pipefail

mode=$1 outroot=$2 input=$3 repeats=$4
shift 4
pairs=("$@")

source "$EXP_ROOT/common.sh" || exit 1
set +u; source "$EXP_ENV_FILE"; set -u
export OMP_NUM_THREADS=$EXP_OMP_THREADS

nodes=$SLURM_JOB_NUM_NODES
setup=$(basename "$(dirname "$input")")      # weak_1x, strong_2x, ...
jobid=$SLURM_JOB_ID
run_minutes=${EXP_RUN_MINUTES:-15}            # hard cap per run (catches hangs)

echo "job $jobid  mode=$mode  setup=$setup  N=$nodes  ranks=$SLURM_NTASKS  input=$input"
echo "nodes: $SLURM_JOB_NODELIST"
echo "variants: ${pairs[*]}  repeats=$repeats  HALO_OVERLAP=$EXP_OVERLAP"

for (( rep = 1; rep <= repeats; rep++ )); do
	# rotate the variant order every repeat so no variant is always first
	n=${#pairs[@]}
	for (( i = 0; i < n; i++ )); do
		pair=${pairs[$(( (i + rep - 1) % n ))]}
		version=${pair%%:*} build=${pair#*:}
		exe=$(exp_executable "$version" "$build")
		campaign=$(exp_campaign "$setup" "$build")
		if [[ $mode == scaling ]]; then
			cdir="$outroot/$version/$campaign"
			tag="${jobid}_r${rep}"
			rdir="$cdir/N${nodes}/$tag"
			out="$cdir/stdout_N${nodes}_${tag}"; err="$cdir/stderr_N${nodes}_${tag}"
			unset EXP_PROFILE_DIR
		else
			rdir="$outroot/$setup/N${nodes}/${version}_${build}"
			out="$rdir/stdout"; err="$rdir/stderr"
			export EXP_PROFILE_DIR="$rdir/trace"
			args="$EXP_PROFILE_ARGS"
			# RCCL API calls only exist in the NCCL builds
			[[ $build == *_nccl && $build != *no_nccl && $EXP_PROFILER == rocprofv3 ]] && args="$args --rccl-trace"
			export EXP_PROFILE_ARGS_RUN="$args"
		fi
		mkdir -p "$rdir/data"
		{
			echo "version=$version commit=${EXP_COMMIT[$version]}"
			echo "build=$build flags=${EXP_BUILD_FLAGS[$build]} HALO_OVERLAP=$EXP_OVERLAP"
			echo "setup=$setup nodes=$nodes ranks=$SLURM_NTASKS jobid=$jobid repeat=$rep"
			echo "input=$input"
			echo "executable=$exe"
			echo "nodelist=$SLURM_JOB_NODELIST"
			echo "machine=$EXP_MACHINE date=$(date -Iseconds)"
			[[ $mode == profile ]] && echo "profiler=$EXP_PROFILER ranks=$EXP_PROFILE_RANKS args=\"$EXP_PROFILE_ARGS_RUN\""
		} > "$rdir/run_info.txt"
		echo "=== [$rep/$repeats] $version $build -> $rdir"
		if [[ ! -x $exe ]]; then echo "missing executable $exe" | tee "$err"; continue; fi
		t0=$(date +%s)
		(
			cd "$rdir" || exit 1
			[[ $mode == profile ]] && export EXP_PROFILE_ARGS="$EXP_PROFILE_ARGS_RUN"
			srun "${EXP_SRUN_EXTRA[@]}" --time="$run_minutes" --cpu-bind="$EXP_CPU_BIND" \
				"$EXP_ROOT/tools/gpu_wrap.sh" "$exe" "$input" > "$out" 2> "$err"
		)
		rc=$?
		echo "exit=$rc  wall=$(( $(date +%s) - t0 ))s  $(grep -m1 -A1 'Cycle loop' "$out" | tr -s ' ' | tr '\n' ' ')"
		echo "exit=$rc" >> "$rdir/run_info.txt"
	done
done
