# Machine description template. Copy to machines/<name>.sh, fill in, and run
# everything with EXP_MACHINE=<name> (or put "export EXP_MACHINE=<name>" in
# your shell). Values below are examples, not working defaults.

EXP_ACCOUNT=${EXP_ACCOUNT:-my_project}            # sbatch --account
EXP_PARTITION=${EXP_PARTITION:-gpu}               # sbatch --partition
EXP_ENV_FILE=${EXP_ENV_FILE:-$EXP_ROOT/machines/<name>.env.sh}
#   The env file loads modules (compiler, MPI, ROCm/CUDA), sets CC/CXX if needed,
#   and may fill the bash array EXP_SRUN_EXTRA=(...) with extra srun options
#   (e.g. network options needed only for multi-node RCCL/NCCL runs).

EXP_RANKS_PER_NODE=${EXP_RANKS_PER_NODE:-4}       # one MPI rank per GPU (or GCD)
EXP_GPUS_PER_NODE=${EXP_GPUS_PER_NODE:-4}
EXP_CPUS_PER_TASK=${EXP_CPUS_PER_TASK:-8}
EXP_OMP_THREADS=${EXP_OMP_THREADS:-8}
EXP_CPU_BIND=${EXP_CPU_BIND:-cores}               # srun --cpu-bind value
EXP_GPU_VISIBLE_VAR=${EXP_GPU_VISIBLE_VAR:-ROCR_VISIBLE_DEVICES}  # CUDA_VISIBLE_DEVICES on NVIDIA
EXP_SBATCH_EXTRA=${EXP_SBATCH_EXTRA:-}             # e.g. "--mem=0 --constraint=gpu"

# AMD:    -DHIP_ON=ON -DAMDGPU_TARGETS=gfx90a -DHIP_ARCH=gfx90a  (gfx942 for MI300)
# NVIDIA: -DHIP_ON=OFF -DCMAKE_CUDA_ARCHITECTURES=80
EXP_CMAKE_ARGS=${EXP_CMAKE_ARGS:--DHIP_ON=ON -DAMDGPU_TARGETS=gfx90a -DHIP_ARCH=gfx90a}
EXP_BUILD_JOBS=${EXP_BUILD_JOBS:-16}

# rocprofv3 (AMD, writes Perfetto .pftrace) or nsys (NVIDIA, .nsys-rep)
EXP_PROFILER=${EXP_PROFILER:-rocprofv3}
