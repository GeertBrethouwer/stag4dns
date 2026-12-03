#!/bin/bash
#
# stag4dns on NSC Arrhenius (GPU nodes: 4 x NVIDIA GH200 each), one MPI rank per GPU.
# Build and run settings follow HiCHAN (github.com/GeertBrethouwer/hichan, examples/arrhenius_job.sh).
# Check the account, partition and module names with the NSC/NAISS documentation (`module avail buildenv`,
# `sinfo`): the values below are placeholders/assumptions.
#
# Get the code once (login node):   git clone https://github.com/GeertBrethouwer/stag4dns.git $HOME/stag4dns
# Then put input.nml in a run directory and submit from there:   sbatch $HOME/stag4dns/examples/arrhenius_job.sh
#
# The job builds stag4dns itself, on the GPU node: the login nodes are x86_64, the GH200 nodes aarch64, and the
# executable runs only on the processor type it was built for. make rebuilds only what changed (also after a
# git pull) and everything if the last build was made on another processor type (build/.arch); a lock file
# keeps jobs that start at the same time from building at once.
#
#SBATCH -J stag4dns
#SBATCH -A naiss20XX-X-XX          # your project
#SBATCH -N 1                       # nodes
#SBATCH --ntasks-per-node=4        # one rank per GH200
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=72         # one Grace CPU (72 cores) per rank
#SBATCH -t 24:00:00
##SBATCH -p gpu                    # GPU partition name on Arrhenius (check with sinfo)

S4=${S4:-$HOME/stag4dns}           # the stag4dns repository

# module, MPI settings (incl. the single-node workaround for Open MPI's OFI components)
source $S4/examples/arrhenius_env.sh

# ---- build on this node
cd $S4 || exit 1
flock $S4/.build.lock make -j 16 CONFIG=configs/arrhenius.mk > $SLURM_SUBMIT_DIR/build.log 2>&1 \
  || { echo "building stag4dns FAILED, see build.log"; tail -30 $SLURM_SUBMIT_DIR/build.log; exit 1; }
echo "stag4dns built for $(cat $S4/build/.arch | cut -d' ' -f1) (build.log)"

# ---- run
cd $SLURM_SUBMIT_DIR
# The NVIDIA HPC SDK MPI (Open MPI/HPC-X) needs PMIx; without --mpi=pmix the tasks start as independent
# singletons that all use GPU 0. stag4dns prints the GPU of every rank at start-up and warns if two share one.
srun --mpi=pmix $S4/stag4dns
# if Slurm does not give each task its own GPU:
#   srun --mpi=pmix --gpus-per-task=1 --gpu-bind=single:1 $S4/stag4dns
