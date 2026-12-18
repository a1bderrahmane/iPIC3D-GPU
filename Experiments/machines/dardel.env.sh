# Runtime/build environment for Dardel GPU nodes (sourced by build.sh and inside every job).
# Pin the versions: list them with `module avail PDC rocm cray-mpich cray-python` and take
# the ROCm closest to LUMI's (rocm/6.4.4; rocprofv3 needs >= 6.2). Unset = the module default.
EXP_DARDEL_PDC=${EXP_DARDEL_PDC:-}      # e.g. 24.11
EXP_DARDEL_ROCM=${EXP_DARDEL_ROCM:-}    # e.g. 6.3.3

module load PDC${EXP_DARDEL_PDC:+/$EXP_DARDEL_PDC}
module load craype-accel-amd-gfx90a
module load rocm${EXP_DARDEL_ROCM:+/$EXP_DARDEL_ROCM}
module load cray-mpich
module load cray-python 2>/dev/null || true   # only needed for the analysis scripts

export MPICH_GPU_SUPPORT_ENABLED=1            # GPU-aware MPI, as on LUMI

# MPI halo exchange only (no RCCL): nothing to add to srun.
EXP_SRUN_EXTRA=()

# ---- compilers for the build (same as LUMI) ----
export PATH=$ROCM_PATH/llvm/bin:$PATH
export CC=hipcc
export CXX=hipcc
export CXXFLAGS="${CXXFLAGS:-} -I${MPICH_DIR}/include"
export HIPFLAGS="$CXXFLAGS --offload-arch=gfx90a"
export LDFLAGS="${LDFLAGS:-} -L${MPICH_DIR}/lib -lmpi ${PE_MPICH_GTL_DIR_amd_gfx90a} ${PE_MPICH_GTL_LIBS_amd_gfx90a}"
