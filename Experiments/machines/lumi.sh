# Machine description for LUMI-G (HPE EX235a: 4x MI250X = 8 GCDs, 64-core Trento).
# Every EXP_* value can also be overridden from the calling shell.
# To port to another system, copy machines/template.sh to machines/<name>.sh
# and run with EXP_MACHINE=<name>.

EXP_ACCOUNT=${EXP_ACCOUNT:-project_465002552}
EXP_PARTITION=${EXP_PARTITION:-standard-g}
EXP_ENV_FILE=${EXP_ENV_FILE:-$EXP_ROOT/machines/lumi.env.sh}   # sourced for build + run

# Node layout
EXP_RANKS_PER_NODE=${EXP_RANKS_PER_NODE:-8}       # one MPI rank per GCD
EXP_GPUS_PER_NODE=${EXP_GPUS_PER_NODE:-8}
EXP_CPUS_PER_TASK=${EXP_CPUS_PER_TASK:-6}
EXP_OMP_THREADS=${EXP_OMP_THREADS:-6}
# Rank i -> 6 cores of the CCD closest to GCD i (same masks as the earlier campaigns)
EXP_CPU_BIND=${EXP_CPU_BIND:-mask_cpu:7e000000000000,7e00000000000000,7e0000,7e000000,7e,7e00,7e00000000,7e0000000000}
EXP_GPU_VISIBLE_VAR=${EXP_GPU_VISIBLE_VAR:-ROCR_VISIBLE_DEVICES}   # set to the local rank id
EXP_SBATCH_EXTRA=${EXP_SBATCH_EXTRA:---mem=0}

# Build
EXP_CMAKE_ARGS=${EXP_CMAKE_ARGS:--DHIP_ON=ON -DAMDGPU_TARGETS=gfx90a -DHIP_ARCH=gfx90a}
EXP_BUILD_JOBS=${EXP_BUILD_JOBS:-16}

# Profiler: rocprofv3 writes Perfetto (.pftrace) traces directly
EXP_PROFILER=${EXP_PROFILER:-rocprofv3}
