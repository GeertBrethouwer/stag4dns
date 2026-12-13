#!/bin/bash
#
# Profile of stag4dns on one Arrhenius GPU node (4 x GH200): Nsight Systems (where the time of a step goes, per
# GPU kernel) and Nsight Compute (why the main kernels take that long), with the production build
# (configs/arrhenius.mk, CUDA Fortran kernels) and the settings of input.nml. Only MPI rank 0 is profiled; the
# other ranks run normally. Section 5 times short runs without profiler, with the CUDA Fortran kernels and
# with the OpenACC kernels only, and checks that both give the same results.
#
# Submit from the run directory of the case to profile (its input.nml and restart are used; nothing in it is
# changed or overwritten: the profile runs write only into profile_<jobid>/):
#   sbatch -A <your-project> $HOME/stag4dns/examples/arrhenius_profile.sh
# or from anywhere, with the run directory in RUN_DIR:
#   sbatch -A <your-project> --export=ALL,RUN_DIR=/path/to/run $HOME/stag4dns/examples/arrhenius_profile.sh
# Then send profile_<jobid>/profile_summary.txt (a few hundred lines). The full reports (.nsys-rep, .ncu-rep)
# are in the same directory and can be opened in the Nsight GUIs.
#
# Settings (environment, e.g. sbatch --export=ALL,NSTEP_NSYS=30 ...):
#   NSTEP_NSYS  time steps of the Nsight Systems run (default 20)
#   NCU_COUNT   kernel launches measured by Nsight Compute (default 40: about one step of the kernels below)
#   NCU_SET     Nsight Compute section set (default full)
#   KERNELS     regular expression of the kernels for Nsight Compute
#   NSTEP_TR    time steps of the runs of section 5 (default 10; 0 = no section 5)
#
#SBATCH -J s4prof
##SBATCH -A naiss20XX-X-XX-gpu     # your project (or sbatch -A ...)
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=72
#SBATCH -t 01:00:00

module load GPU/buildenv-nvhpc/25.9-cu13.0

S4=${S4:-$HOME/stag4dns}
NSTEP_NSYS=${NSTEP_NSYS:-20}
NSTEP_TR=${NSTEP_TR:-10}
NCU_COUNT=${NCU_COUNT:-40}
NCU_SET=${NCU_SET:-full}
KERNELS=${KERNELS:-'mod_cuf|mom_core|scalar_rhs|helmholtz|rk_update|correct_vel|corr_acc|divergence|band_solve|transpose'}

# ---- environment as in arrhenius_job.sh (one node)
NNODES=${SLURM_JOB_NUM_NODES:-${SLURM_NNODES:-1}}
[ "$NNODES" -eq 1 ] || { echo "this script is for one node"; exit 1; }
export OMP_NUM_THREADS=1 UCX_MEMTYPE_CACHE=n NCCL_DEBUG=WARN
export OMPI_MCA_btl=^ofi OMPI_MCA_mtl=^ofi
NCCL_TASK_ENV="NCCL_NET_PLUGIN=none NCCL_NET=Socket"

RUN=$(cd ${RUN_DIR:-$SLURM_SUBMIT_DIR} && pwd) || { echo "run directory ${RUN_DIR:-} not found"; exit 1; }
OUT=$RUN/profile_${SLURM_JOB_ID:-$$}
mkdir -p $OUT/nsys/data $OUT/ncu/data $OUT/bin
SUM=$OUT/profile_summary.txt
exec > >(tee -a $OUT/job.log) 2>&1
[ -f $RUN/input.nml ] || { echo "no input.nml in $RUN"; exit 1; }

# ---- build (configs/arrhenius.mk, as arrhenius_job.sh). Serial make with the main files recompiled, so that
#      the GPU kernel information of the compiler (-Minfo=accel) is complete and not interleaved (minfo.txt).
touch $S4/src/mod_rhs.f90 $S4/src/mod_scalar.f90 $S4/src/mod_implicit.f90 $S4/src/mod_poisson.f90 \
      $S4/src/mod_decomp.F90 $S4/src/mod_cuf.F90
if ! (cd $S4 && make -j 1 CONFIG=configs/arrhenius.mk) > $OUT/build.log 2>&1; then
  echo "building stag4dns FAILED ($OUT/build.log):"; grep -iE -B2 -A3 'error|severe' $OUT/build.log | head -40; exit 1
fi
cp $S4/stag4dns $OUT/bin/stag4dns; X=$OUT/bin/stag4dns
grep -v '^mpifort\|^mpicc' $OUT/build.log > $OUT/minfo.txt

# ---- profilers (from the NVIDIA HPC SDK module, or on the PATH)
find_tool() {
  local t=$1 p
  p=$(command -v $t 2>/dev/null) && { echo $p; return; }
  for d in ${NVHPC_ROOT:-} ${NVHPC:-} $(dirname $(dirname $(command -v nvfortran)) 2>/dev/null)/..; do
    p=$(ls -d $d/profilers/Nsight_*/{bin,target-linux-sbsa-armv8,}/$t 2>/dev/null | head -1)
    [ -n "$p" ] && [ -x "$p" ] && { echo $p; return; }
  done
}
NSYS=$(find_tool nsys); NCU=$(find_tool ncu)
echo "nsys: ${NSYS:-NOT FOUND}"; echo "ncu:  ${NCU:-NOT FOUND}"
[ -n "$NSYS$NCU" ] || { echo "no Nsight tools found (module GPU/buildenv-nvhpc/25.9-cu13.0)"; exit 1; }

# ---- input files of the profile runs: few steps, no restart/stats/sample output, timers on,
#      restart read from the run directory
RF=$(python3 $S4/tools/nml_set.py $RUN/input.nml --get init:restart_file); RF=${RF:-restart}
case $RF in /*) ;; *) RF=$RUN/$RF ;; esac
IT=$(python3 $S4/tools/nml_set.py $RUN/input.nml --get init:init_type)
[ "$IT" = restart ] || echo "NOTE: init_type = '$IT' (not 'restart'): the profile is of the first steps from that initial condition"
mknml() {   # mknml <dir> <nstep> [more items]
  local d=$1 n=$2; shift 2
  python3 $S4/tools/nml_set.py $RUN/input.nml $d/input.nml time:nstep=$n "init:restart_file='$RF'" \
    "output:data_dir='data'" output:iout_restart=0 output:iout_save_stats=0 output:iout_samples=0 \
    output:tout_samples=0.0 output:iout_field=0 output:timing=.true. output:timing_sync=.true. "$@"
}
mknml $OUT/nsys $NSTEP_NSYS
mknml $OUT/ncu 1

# profiler (command in PROF) on rank 0 only
cat > $OUT/rank0.sh << 'EOF'
#!/bin/bash
if [ "${SLURM_PROCID:-0}" = 0 ]; then exec $PROF "$@"; else exec "$@"; fi
EOF
chmod +x $OUT/rank0.sh

NPTS=$(awk 'NR==2{print $1*($2-1)*$3/4}' ${RF%.bin}.hdr 2>/dev/null)   # grid points per rank (4 ranks)
FIRST='mom_u_kernel|mom_core'   # the timeline analyses start at the first momentum kernel

{
echo "stag4dns profile, job ${SLURM_JOB_ID:-}, $(date), node $(hostname)"
echo "stag4dns $(cd $S4 && git log -1 --format='%h %s' 2>/dev/null)"
echo "run directory $RUN"
nvidia-smi --query-gpu=name,memory.total,clocks.max.sm,clocks.max.mem --format=csv,noheader | head -1
} > $SUM

# ---- 1./2. Nsight Systems: NSTEP_NSYS steps, timers, kernel time summary and timeline of rank 0
if [ -n "$NSYS" ]; then
  echo "== Nsight Systems, $NSTEP_NSYS steps"
  cd $OUT/nsys
  export PROF="$NSYS profile -o $OUT/nsys/rank0 --force-overwrite true -t cuda,openacc,nvtx --sample=none --cpuctxsw=none"
  srun --mpi=pmix env $NCCL_TASK_ENV NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT $OUT/rank0.sh $X > run.log 2>&1
  echo "  exit code $?; $OUT/nsys/run.log"
  {
  echo; echo "==================== 1. stag4dns timers ($NSTEP_NSYS steps, under Nsight Systems) ===================="
  grep -E '^  (rhs kernels|momentum equations|scalar right-hand side|projection|slab transposes)' run.log
  grep -E 'cuf check|_cuf: launch|WARNING' run.log
  sed -n '/wall-clock time per time step:/,$p' run.log | grep -v '^NCCL version\|NCCL INFO'
  echo; echo "---- GPUs of the ranks and NCCL transports between them (NCCL_DEBUG=INFO in this run)"
  grep -E '^ rank [0-9]+ on ' run.log
  grep -E 'NCCL INFO (NCCL version|Channel [0-9]+/[0-9]+ : )' run.log | grep -oE 'NCCL version [^ ]+|via [A-Za-z0-9/_]+' | sort | uniq -c
  echo; echo "==================== 2. GPU kernels of rank 0 (Nsight Systems, $NSTEP_NSYS steps) ===================="
  if [ -f rank0.nsys-rep ]; then
    # report names of recent nsys versions, else the older ones (stderr in stats.err)
    : > stats.err
    K=$($NSYS stats -q -r cuda_gpu_kern_sum rank0.nsys-rep 2>>stats.err)
    [ -n "$K" ] || K=$($NSYS stats -q -r gpukernsum rank0.nsys-rep 2>>stats.err)
    echo "$K" | head -60
    K=$($NSYS stats -q -r cuda_gpu_mem_time_sum rank0.nsys-rep 2>>stats.err)
    [ -n "$K" ] || K=$($NSYS stats -q -r gpumemtimesum rank0.nsys-rep 2>>stats.err)
    [ -n "$K" ] || K="(no memops report; stats.err:)"$'\n'"$(tail -5 stats.err)"
    echo; echo "$K" | head -20
    echo; echo "---- GPU timeline of rank 0: idle time, overlap of streams, what the NCCL kernels follow"
    $NSYS stats -q -r cuda_gpu_trace -f csv rank0.nsys-rep > gputrace.csv 2>>stats.err \
      || $NSYS stats -q -r gputrace -f csv rank0.nsys-rep > gputrace.csv 2>>stats.err
    python3 $S4/tools/nsys_gaps.py gputrace.csv "$FIRST" || \
      { echo "(timeline analysis failed; gputrace.csv: $(wc -c < gputrace.csv) bytes; stats.err:)"; tail -5 stats.err; }
    echo; echo "---- what rank 0 does on the host while its GPU is idle"
    echo "(host-side tracing overhead also shows up here as idle time: compare the timers of section 5)"
    [ -f rank0.sqlite ] || $NSYS export --type sqlite -o rank0.sqlite rank0.nsys-rep > /dev/null 2>&1
    python3 $S4/tools/nsys_idle.py rank0.sqlite "$FIRST" 20 || echo "(idle analysis failed)"
    echo; echo "---- CUDA API calls of rank 0 (host time, e.g. waiting in cudaStreamSynchronize)"
    K=$($NSYS stats -q -r cuda_api_sum rank0.nsys-rep 2>>stats.err)
    [ -n "$K" ] || K=$($NSYS stats -q -r cudaapisum rank0.nsys-rep 2>>stats.err)
    [ -n "$K" ] || K="(no API report; stats.err:)"$'\n'"$(tail -5 stats.err)"
    echo "$K" | head -22
  else
    echo "no report: see $OUT/nsys/run.log"; tail -20 run.log
  fi
  } >> $SUM
fi

# metrics of the Nsight Compute tables (tools/ncu_summary.py)
M=gpu__time_duration.sum,dram__bytes.sum,dram__bytes_read.sum,dram__bytes_write.sum
M=$M,dram__throughput.avg.pct_of_peak_sustained_elapsed,gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed
M=$M,sm__throughput.avg.pct_of_peak_sustained_elapsed
M=$M,launch__registers_per_thread,launch__block_size,launch__grid_size
M=$M,sm__warps_active.avg.pct_of_peak_sustained_active,sm__maximum_warps_per_active_cycle_pct
M=$M,l1tex__t_sector_hit_rate.pct,lts__t_sector_hit_rate.pct
M=$M,smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct
M=$M,l1tex__t_bytes_pipe_lsu_mem_local_op_ld.sum,l1tex__t_bytes_pipe_lsu_mem_local_op_st.sum

# ---- 3. Nsight Compute: the main kernels of one step. (At their first call the CUDA Fortran kernels are
#      checked against the OpenACC kernels, so these also appear once.)
if [ -n "$NCU" ]; then
  echo "== Nsight Compute, set $NCU_SET, $NCU_COUNT launches of: $KERNELS"
  cd $OUT/ncu
  export PROF="$NCU --set $NCU_SET --metrics $M -k regex:$KERNELS -c $NCU_COUNT --import-source no -f -o $OUT/ncu/rank0"
  srun --mpi=pmix env $NCCL_TASK_ENV $OUT/rank0.sh $X > run.log 2>&1
  echo "  exit code $?; $OUT/ncu/run.log"
  {
  echo; echo "==================== 3. main kernels (Nsight Compute, rank 0, $NPTS points per rank) ===================="
  if [ -f rank0.ncu-rep ]; then
    $NCU -i rank0.ncu-rep --page raw --csv --metrics $M > metrics.csv 2> metrics.err
    python3 $S4/tools/ncu_summary.py metrics.csv $NPTS || { echo "(summary failed)"; head -5 metrics.err; }
    $NCU -i rank0.ncu-rep --page details > $OUT/ncu_details.txt 2>&1
    # stall reasons and instruction/load counts of the right-hand-side kernels (first launch of each)
    $NCU -i rank0.ncu-rep --page raw --csv > raw_all.csv 2> raw_all.err
    echo; echo "---- right-hand-side kernels: warp stall reasons, instructions and loads per point (tools/ncu_stalls.py)"
    python3 $S4/tools/ncu_stalls.py raw_all.csv "${STALL_KERNELS:-mod_cuf_mom|mod_cuf_scal}" $NPTS || { echo "(failed)"; head -3 raw_all.err; }
    echo; echo "---- per kernel: launch, occupancy and speed-of-light sections (all: $OUT/ncu_details.txt)"
    grep -E '^  [A-Za-z_].*\(|Duration|DRAM Throughput|Compute \(SM\) Throughput|Registers Per Thread|Block Size|Achieved Occupancy|Theoretical Occupancy|Local Memory Spilling Requests  ' \
      $OUT/ncu_details.txt | cut -c1-160 | head -300
  else
    echo "no report: see $OUT/ncu/run.log"
    grep -iE 'ERR_NVGPUCTRPERM|permission|==ERROR==|==WARNING==' run.log | sort -u | head -10
  fi
  } >> $SUM
fi

# ---- 4. compiler information of the kernels
R='mom_core|scalar_rhs|helmholtz_oop|helmholtz_oop2|rk_update|correct_vel|corr_acc|add_halo_xz|divergence|band_solve_s|transpose_y_to_s|transpose_s_to_y'
{
echo; echo "==================== 4. compiler (-Minfo=accel) of the main routines ===================="
awk -v r="^($R):\$" '$0 ~ r {p=1; print; next} /^[a-z_0-9]+:$/ {p=0} p' $OUT/minfo.txt | head -250
grep -iE 'mod_cuf|_kernel' $OUT/build.log | grep -iE 'regist|spill|smem|shared' | head -10
} >> $SUM

# ---- 5. timers of short runs without profiler: CUDA Fortran kernels (as input.nml) and OpenACC kernels only
if [ "$NSTEP_TR" -gt 0 ] 2>/dev/null; then
  echo >> $SUM; echo "==================== 5. timers without profiler ($NSTEP_TR steps each) ====================" >> $SUM
  for c in input acc; do
    V=$OUT/run_$c; mkdir -p $V/data; cd $V
    if [ $c = acc ]; then
      mknml $V $NSTEP_TR parallel:mom_cuf=.false. parallel:scal_cuf=.false. parallel:proj_cuf=.false.
      lab="OpenACC kernels only (mom_cuf, scal_cuf, proj_cuf = .false.)"
    else
      mknml $V $NSTEP_TR; lab="settings of input.nml"
    fi
    echo "== $lab"
    srun --mpi=pmix env $NCCL_TASK_ENV $X > run.log 2>&1
    echo "  exit code $?; $V/run.log"
    {
    echo; echo "---- $lab"
    grep -E 'cuf check|_cuf: launch|WARNING' run.log
    sed -n '/wall-clock time per time step:/,$p' run.log | grep -v '^NCCL'
    echo "  last step: $(grep -E '^ +step +[0-9]+ +t = ' run.log | tail -1)"
    } >> $SUM
  done
  a=$(grep -E '^ +step +[0-9]+ +t = ' $OUT/run_input/run.log | tail -1)
  b=$(grep -E '^ +step +[0-9]+ +t = ' $OUT/run_acc/run.log | tail -1)
  if [ -n "$a" ] && [ "$a" = "$b" ]; then echo "last log lines identical" >> $SUM
  else echo "last log lines DIFFER (should agree; see the check lines above)" >> $SUM; fi
fi

echo "done: send $SUM"
