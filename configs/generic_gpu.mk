#
# any NVIDIA GPU system with the NVIDIA HPC SDK (nvfortran) and a CUDA-aware MPI
# (A100: cc80, H100/GH200: cc90)
#
FC     := mpifort
GPU    := 1
GPU_CC := cc80,cc90
FFLAGS := -O3 -fast
