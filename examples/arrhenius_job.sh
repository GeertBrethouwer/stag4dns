#!/bin/bash
#
# stag4dns on NSC Arrhenius (GPU nodes: 4 x NVIDIA GH200 each), one MPI rank per GPU.
# Modelled on the HiCHAN job script that runs on Arrhenius (same module, MPI and NCCL settings, srun line).
#
# Get the code once (login node):  git clone https://github.com/GeertBrethouwer/stag4dns.git $HOME/stag4dns
# Put input.nml in a run directory and submit from there, with your project:
#   sbatch -A <your-project> $HOME/stag4dns/examples/arrhenius_job.sh
# (or set the project below). The output is in slurm-<jobid>.out, the build log in build.log.
# The build (configs/arrhenius.mk) includes the CUDA Fortran kernels of mod_cuf.F90; to use them (faster,
# results bit-identical to the OpenACC kernels), put in &parallel of input.nml:
#   mom_cuf = .true., scal_cuf = .true.   (and proj_cuf = .true. once the profile shows it pays)
#
#SBATCH -J stag4dns
##SBATCH -A naiss20XX-X-XX-gpu     # your project (or sbatch -A ...)
#SBATCH -p gpu                     # GPU partition
#SBATCH -N 1                       # nodes
#SBATCH --ntasks-per-node=4        # one rank per GH200
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=72         # one Grace CPU (72 cores) per rank
#SBATCH -t 04:00:00

module load GPU/buildenv-nvhpc/25.9-cu13.0

S4=${S4:-$HOME/stag4dns}                             # the stag4dns repository
export OMP_NUM_THREADS=1
# GPU-aware MPI: stag4dns calls MPI (halo exchanges, MPI_Alltoall transposes) directly on GPU buffers
export MPICH_GPU_SUPPORT_ENABLED=1                   # Cray MPICH
export UCX_MEMTYPE_CACHE=n                           # Open MPI / UCX
export NCCL_DEBUG=WARN
# NCCL network, as in the HiCHAN script (stag4dns does its transposes and halo exchanges with NCCL in the GPU
# build: NVLink inside a node, the site's plugin over Slingshot between nodes). The site sets
# NCCL_NET_PLUGIN/NCCL_NET in every task after srun has copied this environment, so a different choice is
# given on the srun line (NCCL_TASK_ENV):
# - one node: the site's libfabric (OFI) NCCL plugin fails -> NCCL_NET_PLUGIN=none NCCL_NET=Socket (NCCL then
#   uses NVLink between the GPUs; Socket is only its transport between nodes)
# - several nodes: the site's settings (Socket would be very slow between the nodes)
# If NCCL fails, set transpose_lib = 'mpi' in &parallel (GPU-aware MPI instead).
# Open MPI: on ONE node its libfabric (OFI) components crash in MPI_Init (segmentation fault in fi_fabric, from
# mca_btl_base_select; also in batch jobs): they are switched off, MPI then uses shared memory / CUDA IPC between
# the GPUs of the node. Several nodes: the site's settings (MPI needs OFI between the nodes; the HiCHAN tests
# showed that Open MPI works there). The site does not reset OMPI_MCA_* in the tasks, so export is enough.
NNODES=${SLURM_JOB_NUM_NODES:-${SLURM_NNODES:-1}}
if [ "$NNODES" -eq 1 ]; then
  NCCL_TASK_ENV="NCCL_NET_PLUGIN=none NCCL_NET=Socket"
  export OMPI_MCA_btl=^ofi
  export OMPI_MCA_mtl=^ofi
else
  NCCL_TASK_ENV=""
  unset OMPI_MCA_btl OMPI_MCA_mtl
fi
echo "$NNODES node(s); set in every task: ${NCCL_TASK_ENV:-(nothing, site NCCL settings)}" \
     "${OMPI_MCA_btl:+OMPI_MCA_btl=$OMPI_MCA_btl OMPI_MCA_mtl=$OMPI_MCA_mtl}"

# ---- build on this node (aarch64; the login nodes are x86_64). Nothing is done if stag4dns is up to date;
# after a git pull only the changed files are compiled; everything if the last build was for another
# processor type (build/.arch). To build beforehand instead, in an interactive allocation on a GPU node:
#   source $S4/examples/arrhenius_env.sh && make -C $S4 CONFIG=configs/arrhenius.mk
if ! (cd $S4 && make -j 16 CONFIG=configs/arrhenius.mk) > $SLURM_SUBMIT_DIR/build.log 2>&1; then
  echo "building stag4dns FAILED (build.log):"; tail -30 $SLURM_SUBMIT_DIR/build.log; exit 1
fi
echo "stag4dns: $(cut -d' ' -f1 $S4/build/.arch) build in $S4 (build.log)"

cd $SLURM_SUBMIT_DIR
# The MPI of the NVIDIA HPC SDK (Open MPI/HPC-X) needs PMIx: with a plain srun the tasks start as independent
# singletons that all use GPU 0. stag4dns prints the GPU of every rank at start-up; every rank must use a
# different GPU (otherwise a WARNING is printed).
srun --mpi=pmix env $NCCL_TASK_ENV $S4/stag4dns
# if Slurm does not give each task its own GPU (or the ranks end up on the same GPU), bind explicitly:
#   srun --mpi=pmix --gpus-per-task=1 --gpu-bind=single:1 env $NCCL_TASK_ENV $S4/stag4dns
