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
# register limit of the momentum RHS kernels: none (profile of 5 Dec 2026: with the default loop order,
# kchunk = 16, a limit of 128 registers spills; 128 helps only with kchunk = 0, zmarch = .false.)
RHS_MAXREG := 0
# register limit of the y-solves of mod_implicit: none until the profile (section 10, IMPL_MAXREGS) shows a gain
IMPL_MAXREG ?= 0
# CUDA Fortran kernels of mod_cuf.F90 (momentum and scalar right-hand sides, shared-memory tiling): built in;
# used with mom_cuf = .true., scal_cuf = .true. in &parallel (profile of 11 Dec 2026, 2048x321x1536 on 4 GPUs:
# 0.444 instead of 0.495 s/step with two scalars, results bit-identical). make ... CUF=0: OpenACC kernels only.
CUF ?= 1
