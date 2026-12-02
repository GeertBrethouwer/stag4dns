#!/bin/bash
#
# stag4dns on NSC Arrhenius (GPU nodes: 4 x NVIDIA GH200 each), one MPI rank per GPU.
# Build and run settings follow HiCHAN (github.com/GeertBrethouwer/hichan, examples/arrhenius_job.sh).
# Check account, partition and module names with the NSC/NAISS documentation (`module avail buildenv`,
# `sinfo`): the values below are placeholders/assumptions.
#
# Build once (login node):
#   module load GPU/buildenv-nvhpc/25.9-cu13.0
#   make CONFIG=configs/arrhenius.mk
#
#SBATCH -J stag4dns
#SBATCH -A naiss20XX-X-XX          # your project
#SBATCH -N 1                       # nodes
#SBATCH --ntasks-per-node=4        # one rank per GH200
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=72         # one Grace CPU (72 cores) per rank
#SBATCH -t 24:00:00
##SBATCH -p gpu                    # GPU partition name on Arrhenius (check with sinfo)

module load GPU/buildenv-nvhpc/25.9-cu13.0      # the module used for the build

STAG4DNS=$HOME/stag4dns/stag4dns                # the executable
export OMP_NUM_THREADS=1
# stag4dns calls MPI directly on GPU buffers (halo exchanges, transposes): CUDA-aware MPI is required.
export UCX_MEMTYPE_CACHE=n                      # Open MPI / UCX (NVIDIA HPC SDK MPI)
export MPICH_GPU_SUPPORT_ENABLED=1              # only relevant if built with Cray MPICH instead
# Open MPI: on ONE node its libfabric (OFI) components crash in MPI_Init on Arrhenius (HiCHAN's
# experience), so they are switched off and MPI uses shared memory / CUDA IPC; between nodes the
# site's settings are needed.
NNODES=${SLURM_JOB_NUM_NODES:-${SLURM_NNODES:-1}}
if [ "$NNODES" -eq 1 ]; then
  export OMPI_MCA_btl=^ofi
  export OMPI_MCA_mtl=^ofi
else
  unset OMPI_MCA_btl OMPI_MCA_mtl
fi

cd $SLURM_SUBMIT_DIR
# The NVIDIA HPC SDK MPI (Open MPI/HPC-X) needs PMIx; without --mpi=pmix the tasks start as
# independent singletons that all use GPU 0. stag4dns prints the GPU of every rank at start-up and
# warns if two ranks share one.
srun --mpi=pmix $STAG4DNS
# if Slurm does not give each task its own GPU:
#   srun --mpi=pmix --gpus-per-task=1 --gpu-bind=single:1 $STAG4DNS
# alternative launcher (the MPI used for the build):
#   mpirun -np $SLURM_NTASKS --map-by ppr:4:node $STAG4DNS
