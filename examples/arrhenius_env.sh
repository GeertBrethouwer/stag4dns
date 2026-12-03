# Environment for stag4dns on NSC Arrhenius (GH200 nodes) in an INTERACTIVE allocation on a GPU node
# (salloc ...; srun --pty bash): source it before make or srun:
#   source $HOME/stag4dns/examples/arrhenius_env.sh
# Batch jobs: examples/arrhenius_job.sh (it sets the same, without the OFI workaround below).
module load GPU/buildenv-nvhpc/25.9-cu13.0          # NVIDIA HPC SDK (nvfortran, cuFFT) + Open MPI
export OMP_NUM_THREADS=1
export UCX_MEMTYPE_CACHE=n                          # Open MPI / UCX with GPU buffers (CUDA-aware MPI)
export NCCL_NET_PLUGIN=none NCCL_NET=Socket          # one node (as in the job script; NCCL is not needed)
# In an srun step started from an interactive shell, Open MPI's libfabric (OFI) components crashed in MPI_Init
# (segmentation fault in fi_fabric, from mca_btl_base_select): they are switched off for single-node runs (MPI
# then uses shared memory / CUDA IPC). Between nodes they are needed: keep the site's settings there.
NNODES=${SLURM_JOB_NUM_NODES:-${SLURM_NNODES:-1}}
if [ "$NNODES" -eq 1 ]; then
  export OMPI_MCA_btl=^ofi
  export OMPI_MCA_mtl=^ofi
else
  unset OMPI_MCA_btl OMPI_MCA_mtl
fi
