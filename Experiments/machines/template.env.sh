# Environment template: everything needed to build and run iPIC3D on this system.
# module load <compiler> <mpi> <rocm-or-cuda> <python3 with matplotlib/pandas>
# export MPICH_GPU_SUPPORT_ENABLED=1          # GPU-aware MPI if your MPI needs it
EXP_SRUN_EXTRA=()
