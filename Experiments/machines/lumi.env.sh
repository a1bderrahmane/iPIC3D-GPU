# Runtime/build environment for LUMI-G (sourced by build.sh and inside every job).
# Copied from iPIC3D-GPU/lumiProfile.profile (the profile used for the earlier
# scaling campaigns), without the user-specific IPIC3D_* exports at its end.

module --force purge
module load LUMI/25.09 partition/G
module load lumi-tools/26.06
module load PrgEnv-cray/8.6.0
module load craype-accel-amd-gfx90a
module load rocm/6.4.4
module load cray-mpich/9.0.1
module load cray-python/3.11.7
module load lumi-CrayPath/0.1

export MPICH_GPU_SUPPORT_ENABLED=1

# ---- RCCL (only used by the *_nccl builds) ----
export NCCL_IGNORE_CPU_AFFINITY=1
export NCCL_NCHANNELS_PER_PEER=32

# aws-ofi-nccl plugin for multi-node RCCL over Slingshot. Override
# EXP_RCCL_OFI_PREFIX if the plugin lives elsewhere.
EXP_RCCL_OFI_PREFIX=${EXP_RCCL_OFI_PREFIX:-/pfs/lustrep4/users/bouziane/RCCLtest/.local/aws-ofi-nccl-1.21.1-rocm-6.4.4}
EXP_SRUN_EXTRA=()
if [[ "${SLURM_NNODES:-1}" -gt 1 ]]; then
  export NCCL_NET_PLUGIN="${EXP_RCCL_OFI_PREFIX}/lib/librccl-net.so"
  if [[ ! -r "${NCCL_NET_PLUGIN}" ]]; then
    echo "RCCL OFI plugin not found: ${NCCL_NET_PLUGIN}" >&2
    return 1 2>/dev/null || exit 1
  fi
  export LD_LIBRARY_PATH="${EXP_RCCL_OFI_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
  export NCCL_NET=OFI
  export FI_PROVIDER=cxi
  export HSA_FORCE_FINE_GRAIN_PCIE=1
  export FI_MR_CACHE_MONITOR=userfaultfd
  export FI_CXI_DISABLE_HOST_REGISTER=1
  export FI_CXI_DEFAULT_CQ_SIZE=131072
  export FI_CXI_RDZV_PROTO=alt_read
  # Load-bearing for the graph-captured RCCL exchange (see lumiProfile.profile).
  export FI_CXI_RDZV_EAGER_SIZE=0
  export FI_CXI_RDZV_THRESHOLD=0
  export FI_CXI_RDZV_GET_MIN=0
  export FI_CXI_DEFAULT_TX_SIZE=2048
  export FI_CXI_RX_MATCH_MODE=hybrid
  export NCCL_CROSS_NIC=0
  export NCCL_NET_GDR_LEVEL=PHB
  export NCCL_SOCKET_IFNAME=hsn0,hsn1,hsn2,hsn3
  EXP_SRUN_EXTRA=(--network=disable_rdzv_get)
fi

# ---- compilers for the build ----
export PATH=$ROCM_PATH/llvm/bin:$PATH
export CC=hipcc
export CXX=hipcc
export CXXFLAGS="${CXXFLAGS:-} -I${MPICH_DIR}/include"
export HIPFLAGS="$CXXFLAGS --offload-arch=gfx90a"
export LDFLAGS="${LDFLAGS:-} -L${MPICH_DIR}/lib -lmpi ${PE_MPICH_GTL_DIR_amd_gfx90a} ${PE_MPICH_GTL_LIBS_amd_gfx90a}"
