# Shared settings for build.sh, scaling.sh, profile.sh. Sourced, not executed.
# Edit the "What is compared" block to change versions or build configurations.

EXP_ROOT=${EXP_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}
export EXP_ROOT

# ---------------------------------------------------------------- machine
if [[ -z ${EXP_MACHINE:-} ]]; then
	if [[ -d /appl/lumi ]]; then EXP_MACHINE=lumi
	elif [[ -d /cfs/klemming ]]; then EXP_MACHINE=dardel
	else
		echo "EXP_MACHINE is not set and this is not LUMI: create machines/<name>.sh from machines/template.sh and export EXP_MACHINE=<name>" >&2
		return 1 2>/dev/null || exit 1
	fi
fi
export EXP_MACHINE
if [[ ! -r $EXP_ROOT/machines/$EXP_MACHINE.sh ]]; then
	echo "No machine file: $EXP_ROOT/machines/$EXP_MACHINE.sh" >&2
	return 1 2>/dev/null || exit 1
fi
# shellcheck disable=SC1090
source "$EXP_ROOT/machines/$EXP_MACHINE.sh"

# ---------------------------------------------------------------- what is compared
# Code versions. Each one is built from sources/<version>.tar.gz (made from the
# git commit below by tools/make_sources.sh), so no git access is needed on
# another machine.
EXP_VERSIONS=(before after)
declare -A EXP_COMMIT=(
	[before]=4f027bf3a3b444b701fbf56f90c1f33a4e528932   # 8587373 + Dardel uncommitted src patch (baseline of the earlier campaigns)
	# beforemk = before + sources/beforemk.patch: a ROCTx range "T:<timer label>" around each GpuStageTimer
	# interval (MaxwellImage, CalculateB, hat functions), for trace analysis. Not in EXP_VERSIONS: pass --versions beforemk.
	[beforemk]=4f027bf3a3b444b701fbf56f90c1f33a4e528932
	[after]=22c9ca820bb228c06ff8792b35ebd92af822acfd    # branch solver-opt: combined solver + particle-kernel optimisations, incl. __launch_bounds__(256) on cellAwareMomentKernel (was 83f371e until 2026-12-17)
)

# Build configurations. Names match the earlier campaign folders
# (weak_scaling_graph_nccl, ...). USE_NCCL needs CUDA_GRAPH, so there is no
# "no_graph_nccl".
# A machine file may narrow the default list with EXP_MACHINE_BUILDS (Dardel: no RCCL build).
read -ra EXP_BUILDS <<< "${EXP_MACHINE_BUILDS:-graph_nccl graph_no_nccl no_graph_no_nccl}"
declare -A EXP_BUILD_FLAGS=(
	[graph_nccl]="-DCUDA_GRAPH=ON -DUSE_NCCL=ON"
	[graph_no_nccl]="-DCUDA_GRAPH=ON -DUSE_NCCL=OFF"
	[no_graph_no_nccl]="-DCUDA_GRAPH=OFF -DUSE_NCCL=OFF"
)
# Halo/compute overlap in the GPU field solver (HALO_OVERLAP): ON (default) or OFF.
#   EXP_OVERLAP=OFF ./build.sh ; EXP_OVERLAP=OFF ./scaling.sh ; EXP_OVERLAP=OFF ./profile.sh
# OFF binaries go to builds/<version>_<build>_no_overlap/ and results/profiles
# default to the tag main_no_overlap, so they never mix with the ON runs.
EXP_OVERLAP=${EXP_OVERLAP:-ON}
case $EXP_OVERLAP in
	ON | OFF) ;;
	*) echo "EXP_OVERLAP must be ON or OFF (got '$EXP_OVERLAP')" >&2; return 1 2>/dev/null || exit 1 ;;
esac
export EXP_OVERLAP
EXP_BUILD_SUFFIX="" EXP_DEFAULT_TAG=main
if [[ $EXP_OVERLAP == OFF ]]; then EXP_BUILD_SUFFIX=_no_overlap EXP_DEFAULT_TAG=main_no_overlap; fi

EXP_COMMON_CMAKE="-DCMAKE_BUILD_TYPE=Release -DUSE_ADIOS2=OFF -DUSE_HDF5=OFF -DGPU_SOLVER=ON -DHALO_OVERLAP=$EXP_OVERLAP"

# Problem setups: weak/strong x 1x/2x compute (see inputs/make_inputs.py)
EXP_SETUPS=(weak_1x weak_2x strong_1x strong_2x)

exp_build_dir() { echo "$EXP_ROOT/builds/$1_$2$EXP_BUILD_SUFFIX"; }   # version build
exp_executable() { echo "$(exp_build_dir "$1" "$2")/iPIC3D"; }

# campaign folder name, same convention as share/scaling/weak/*
exp_campaign() {   # setup build
	local kind=${1%_*} factor=${1#*_}
	local name="${kind}_scaling_$2"
	[[ $factor == 2x ]] && name="${name}_2xCompute"
	echo "$name"
}

exp_split_list() { tr ',' ' ' <<< "$1"; }   # "a,b" -> "a b"
