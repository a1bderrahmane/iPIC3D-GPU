#!/bin/bash
# Per-rank launcher used by srun: pins the rank to its GPU and, if profiling is
# requested for this rank, runs it under the profiler.
#   EXP_GPU_VISIBLE_VAR   name of the GPU-selection variable (ROCR_VISIBLE_DEVICES, CUDA_VISIBLE_DEVICES)
#   EXP_PROFILE_DIR       if set, profile into this directory
#   EXP_PROFILE_RANKS     "all" or a comma list of global ranks (default 0)
#   EXP_PROFILE_ARGS      profiler options (from profile.sh)
#   EXP_PROFILER          rocprofv3 | nsys
local_id=${SLURM_LOCALID:-0}
rank=${SLURM_PROCID:-0}
export "${EXP_GPU_VISIBLE_VAR:-ROCR_VISIBLE_DEVICES}=${local_id}"

if [[ -n ${EXP_PROFILE_DIR:-} ]]; then
	ranks=${EXP_PROFILE_RANKS:-0}
	if [[ $ranks == all || ",$ranks," == *",$rank,"* ]]; then
		mkdir -p "$EXP_PROFILE_DIR"
		case ${EXP_PROFILER:-rocprofv3} in
			rocprofv3)
				# shellcheck disable=SC2086
				exec rocprofv3 $EXP_PROFILE_ARGS -d "$EXP_PROFILE_DIR" -o "rank${rank}" -- "$@" ;;
			nsys)
				# shellcheck disable=SC2086
				exec nsys profile $EXP_PROFILE_ARGS -o "$EXP_PROFILE_DIR/rank${rank}" "$@" ;;
			*)
				echo "Unknown EXP_PROFILER=${EXP_PROFILER}" >&2; exit 2 ;;
		esac
	fi
fi
exec "$@"
