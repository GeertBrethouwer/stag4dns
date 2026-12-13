#
# NSC Arrhenius, GPU partition: 4 x NVIDIA GH200 (Grace Hopper, sm_90) per node
# (same environment as HiCHAN, github.com/GeertBrethouwer/hichan, configs/arrhenius.mk)
#
#   module load GPU/buildenv-nvhpc/25.9-cu13.0     # NVIDIA HPC SDK + CUDA-aware MPI; check `module avail buildenv`
#   make CONFIG=configs/arrhenius.mk
#
# Build ON A GPU NODE (aarch64): the login nodes are x86_64, and -tp=neoverse-v2 / the executable are for the
# Grace CPU. examples/arrhenius_job.sh runs make itself on the node; by hand: an interactive allocation
#   salloc -A <project> -p <gpu-partition> -N 1 --gpus-per-node=1 -t 00:30:00;  srun --pty bash
#
# mpifort is the Open MPI (HPC-X) wrapper of the NVIDIA HPC SDK around nvfortran.
# Run with srun --mpi=pmix, one rank per GPU (examples/arrhenius_job.sh).
#
FC     := mpifort
CC     := mpicc
GPU    := 1
NCCL   := 1          # NCCL transposes/halo exchanges (transpose_lib = 'auto'/'nccl'); NCCL := 0: MPI only
GPU_CC := cc90
# -tp=neoverse-v2 targets the Grace CPU (host code); the GPU code is generated for sm_90
FFLAGS := -O3 -fast -tp=neoverse-v2
# CUDA Fortran kernels of mod_cuf.F90 (momentum and scalar right-hand sides, projection; shared-memory
# tiling): built in and used by default (switches mom_cuf, scal_cuf, proj_cuf in &parallel; 2048x321x1536 on
# 4 GPUs with two scalars: 0.42 instead of 0.48 s/step, results bit-identical). make ... CUF=0: OpenACC only.
CUF ?= 1
