# Machine description for Dardel GPU nodes (PDC, KTH). Same node type as LUMI-G:
# HPE EX235a, 4x MI250X = 8 GCDs, 64-core AMD Trento. Detected automatically when
# /cfs/klemming exists; otherwise export EXP_MACHINE=dardel.
# Every EXP_* value can be overridden from the calling shell.

# Slurm project (naissYYYY-X-NN). Required for submitting jobs.
EXP_ACCOUNT=${EXP_ACCOUNT:-}
if [[ -z $EXP_ACCOUNT ]]; then
	echo "machines/dardel.sh: export EXP_ACCOUNT=naissYYYY-X-NN before submitting jobs" >&2
fi
EXP_PARTITION=${EXP_PARTITION:-gpu}
EXP_ENV_FILE=${EXP_ENV_FILE:-$EXP_ROOT/machines/dardel.env.sh}

# Node layout: identical to LUMI so the inputs (8 ranks/node) and the CPU masks carry over.
EXP_RANKS_PER_NODE=${EXP_RANKS_PER_NODE:-8}
EXP_GPUS_PER_NODE=${EXP_GPUS_PER_NODE:-8}
EXP_CPUS_PER_TASK=${EXP_CPUS_PER_TASK:-6}
EXP_OMP_THREADS=${EXP_OMP_THREADS:-6}
# Rank i -> 6 cores of the CCD closest to GCD i (the LUMI masks). Check once on Dardel with
#   srun -N1 -n8 --cpu-bind=verbose,$EXP_CPU_BIND true
# and change only if Dardel reserves different cores.
EXP_CPU_BIND=${EXP_CPU_BIND:-mask_cpu:7e000000000000,7e00000000000000,7e0000,7e000000,7e,7e00,7e00000000,7e0000000000}
EXP_GPU_VISIBLE_VAR=${EXP_GPU_VISIBLE_VAR:-ROCR_VISIBLE_DEVICES}
EXP_SBATCH_EXTRA=${EXP_SBATCH_EXTRA:---mem=0}

# Dardel's GPU partition has about 60 nodes: node counts above this are skipped (no N64).
EXP_MAX_NODES=${EXP_MAX_NODES:-32}
# No RCCL/aws-ofi-nccl setup here: build only the MPI-halo configurations by default.
EXP_MACHINE_BUILDS=${EXP_MACHINE_BUILDS:-graph_no_nccl no_graph_no_nccl}

# Build
EXP_CMAKE_ARGS=${EXP_CMAKE_ARGS:--DHIP_ON=ON -DAMDGPU_TARGETS=gfx90a -DHIP_ARCH=gfx90a}
EXP_BUILD_JOBS=${EXP_BUILD_JOBS:-16}

# rocprofv3 ships with ROCm >= 6.2. With an older ROCm, profile.sh cannot run.
EXP_PROFILER=${EXP_PROFILER:-rocprofv3}
