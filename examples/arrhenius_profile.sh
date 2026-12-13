#!/bin/bash
#
# Profile of stag4dns on one Arrhenius GPU node (4 x GH200): Nsight Systems (where the time of a step goes, per
# GPU kernel) and Nsight Compute (why the main kernels take that long). Only MPI rank 0 is profiled; the other
# ranks run normally.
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
#   NCU_COUNT   kernel launches measured by Nsight Compute (default 30: about two RK stages of the kernels below)
#   NCU_SET     Nsight Compute section set (default full)
#   KERNELS     regular expression of the kernels for Nsight Compute
#   IMPL_MAXREGS register limits of the y-solves (helmholtz_oop/oop2) to compare in section 10 (make
#               IMPL_MAXREG=..., CUF=1 builds, all CUDA kernels, NSCAL scalars; default empty: skip;
#               measured 12 Dec 2026: "64 80" spill and are slower)
#   MAXREGS     register limits of the momentum kernels to compare (make RHS_MAXREG=..., default "0";
#               0 = no limit; "" = no comparison)
#   LOOPS       loop orders to compare: &parallel items, several joined by commas (default
#               "kchunk=16 kchunk=16,mom_cuf=.true. kchunk=16,mom_cuf=.true.,mom_cuf_u2=.true."; kchunk=0
#               means zmarch=.false.; zmarch=.true. also possible; mom_split/mom_cuf/mom_cuf_u2=.false.
#               unless given;
#               items with mom_cuf run with the CUF=1 build, see CUF; mom_cuf_eqs (default uvw) chooses
#               the equations done by the CUDA kernels)
#   VAR_KERNELS, VAR_COUNT   kernels and launches measured per variant (default 'mom_core|mod_cuf', 9: u, v, w
#               three times, or with mom_split the two kernels of each; with mom_cuf the first call
#               also runs the OpenACC kernels once, as the reference of the check)
#   MOM_SPLIT   values of mom_split (&parallel) to time in section 7 (default ".false."; "" = none);
#               NSTEP_TR steps each; with CUF also mom_cuf=.true.
#   NSCAL       numbers of scalars to time in section 9 (default "2"; "" = none; scalars not in the restart
#               are initialised from sinit of input.nml), NSTEP_TR steps each, plus Nsight Compute of the
#               scalar kernels with the last value; with CUF also with scal_cuf=.true. (CUDA Fortran
#               kernel of the scalar right-hand side)
#   CUF         1 (default): also build with make ... CUF=1 (CUDA Fortran kernels of mod_cuf.F90, switches
#               mom_cuf, scal_cuf); if that build fails, its variants are skipped. The other builds are made
#               with CUF=0, and all runs start with mom_cuf = scal_cuf = .false. (whatever input.nml says):
#               sections 1-3 are of the OpenACC kernels, the CUDA kernels only where a variant sets them
#   NCCL_TUNE   NCCL settings to time in section 8 (environment of the ranks; items of several variables
#               joined by commas, "default" = none), NSTEP_TR steps each; default "" = no section 8
#               (profile of 8 Dec 2026: P2P chunk size and channel numbers make no difference), e.g.
#               NCCL_TUNE="default NCCL_P2P_NVL_CHUNKSIZE=1048576 NCCL_MIN_P2P_NCHANNELS=16"
#   P2P_MB      sizes (MB per rank) of the GPU exchange benchmark tools/p2p_bench.c in section 12 (default
#               "2016 504 126": one whole slab transpose of the production case, a quarter (tr_chunks = 4),
#               a sixteenth; "" = no section 12)
#   U2MINB      if set (e.g. 1): extra CUF=1 build with make ... U2MINB=$U2MINB (launch bound of
#               mom_u2_kernel: 1 = up to 255 registers, one block per SM), used by the mom_cuf_u2 runs
#               (section 5 variant with mom_cuf_u2=.true., section 9 n,pu2); default empty: the CUF build
#   PROJ_TYS    tile heights of the projection kernels measured in section 11 (default 8)
#   TR_CHUNKS   values of tr_chunks (&parallel, pieces of the slab transposes) to time in section 6
#               (default "1 2 4 8"; "" = none); NSTEP_TR steps each (default 10)
# The variants are measured with Nsight Compute (one 1-step run each, rank 0) in section 5; sections 1-3 are
# of the default build (register limit of configs/arrhenius.mk) with the loop order of input.nml.
#
#SBATCH -J s4prof
##SBATCH -A naiss20XX-X-XX-gpu     # your project (or sbatch -A ...)
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=72
#SBATCH -t 02:30:00

module load GPU/buildenv-nvhpc/25.9-cu13.0

S4=${S4:-$HOME/stag4dns}
NSTEP_NSYS=${NSTEP_NSYS:-20}
TR_CHUNKS=${TR_CHUNKS-1 2 4 8}
NSTEP_TR=${NSTEP_TR:-10}
NCU_COUNT=${NCU_COUNT:-30}
NCU_SET=${NCU_SET:-full}
MAXREGS=${MAXREGS-0}
LOOPS=${LOOPS-kchunk=16 kchunk=16,mom_cuf=.true. kchunk=16,mom_cuf=.true.,mom_cuf_u2=.true.}
MOM_SPLIT=${MOM_SPLIT-.false.}
NSCAL=${NSCAL-2}
CUF=${CUF:-1}
NCCL_TUNE=${NCCL_TUNE-}
IMPL_MAXREGS=${IMPL_MAXREGS-}
VAR_KERNELS=${VAR_KERNELS:-mom_core|mod_cuf}
VAR_COUNT=${VAR_COUNT:-9}
KERNELS=${KERNELS:-'mom_core|momentum_rhs|rk_update|scalar_rhs|helmholtz|correct_vel|divergence|project_incremental|shift_u|bulk_velocity|band_solve'}

# ---- environment as in arrhenius_job.sh (one node)
NNODES=${SLURM_JOB_NUM_NODES:-${SLURM_NNODES:-1}}
[ "$NNODES" -eq 1 ] || { echo "this script is for one node"; exit 1; }
export OMP_NUM_THREADS=1 UCX_MEMTYPE_CACHE=n NCCL_DEBUG=WARN
export OMPI_MCA_btl=^ofi OMPI_MCA_mtl=^ofi
NCCL_TASK_ENV="NCCL_NET_PLUGIN=none NCCL_NET=Socket"

RUN=$(cd ${RUN_DIR:-$SLURM_SUBMIT_DIR} && pwd) || { echo "run directory ${RUN_DIR:-} not found"; exit 1; }
OUT=$RUN/profile_${SLURM_JOB_ID:-$$}
mkdir -p $OUT/nsys/data $OUT/ncu/data
SUM=$OUT/profile_summary.txt
exec > >(tee -a $OUT/job.log) 2>&1
[ -f $RUN/input.nml ] || { echo "no input.nml in $RUN"; exit 1; }

# ---- builds: one executable per register limit of the momentum kernels (RHS_MAXREG) of the comparison,
#      the default (configs/arrhenius.mk) last, so that the build in $S4 is the normal one afterwards. The
#      GPU kernel information of the compiler (-Minfo=accel) of the default build goes to minfo.txt.
mkdir -p $OUT/bin
# CUDA Fortran test build (CUF=1) first; a failure only drops the mom_cuf variants
XC=; CUFMSG="CUF build: not requested (CUF=$CUF)"
if [ "$CUF" = 1 ]; then
  touch $S4/src/mod_rhs.f90 $S4/src/mod_param.f90 $S4/src/mod_scalar.f90
  if (cd $S4 && make -j 1 CONFIG=configs/arrhenius.mk CUF=1) > $OUT/build_cuf.log 2>&1; then
    cp $S4/stag4dns $OUT/bin/stag4dns_cuf; XC=$OUT/bin/stag4dns_cuf; CUFMSG="CUF build: ok"
  else
    CUFMSG="CUF build FAILED (mom_cuf variants skipped), $OUT/build_cuf.log:"$'\n'"$(grep -iE -B2 -A3 'error|severe' $OUT/build_cuf.log | head -40)"
  fi
  echo "$CUFMSG"
fi
# CUF=1 build with another launch bound of mom_u2_kernel (U2MINB), for the mom_cuf_u2 runs
XU2=$XC; U2LAB=
if [ -n "$XC" ] && [ -n "$U2MINB" ]; then
  if (cd $S4 && make -j 1 CONFIG=configs/arrhenius.mk CUF=1 U2MINB=$U2MINB) > $OUT/build_u2.log 2>&1; then
    cp $S4/stag4dns $OUT/bin/stag4dns_cuf_u2m$U2MINB; XU2=$OUT/bin/stag4dns_cuf_u2m$U2MINB; U2LAB=" U2MINB=$U2MINB"
    echo "CUF build U2MINB=$U2MINB: ok"
  else
    echo "CUF build U2MINB=$U2MINB FAILED ($OUT/build_u2.log); mom_cuf_u2 runs use the CUF build"
    grep -iE -B2 -A3 'error|severe' $OUT/build_u2.log | head -20
  fi
fi
# builds with a register limit of the y-solves (section 10), CUF=1 as in production
IMPLB=
if [ -n "$XC" ]; then
  for r in $IMPL_MAXREGS; do
    touch $S4/src/mod_implicit.f90
    if (cd $S4 && make -j 1 CONFIG=configs/arrhenius.mk CUF=1 IMPL_MAXREG=$r) > $OUT/build_impl$r.log 2>&1; then
      cp $S4/stag4dns $OUT/bin/stag4dns_impl$r; IMPLB="$IMPLB $r"
    else
      echo "build IMPL_MAXREG=$r FAILED ($OUT/build_impl$r.log)"
    fi
  done
fi
for r in $MAXREGS default; do
  # (serial make: the compiler messages of different files must not be interleaved)
  touch $S4/src/mod_rhs.f90 $S4/src/mod_implicit.f90 $S4/src/mod_poisson.f90 $S4/src/stag4dns.f90 $S4/src/mod_param.f90
  MK="make -j 1 CONFIG=configs/arrhenius.mk CUF=0"; [ $r = default ] || MK="$MK RHS_MAXREG=$r"
  if ! (cd $S4 && $MK) > $OUT/build_r$r.log 2>&1; then
    echo "building stag4dns ($MK) FAILED ($OUT/build_r$r.log):"; tail -30 $OUT/build_r$r.log; exit 1
  fi
  cp $S4/stag4dns $OUT/bin/stag4dns_r$r
done
grep -v '^mpifort\|^mpicc' $OUT/build_rdefault.log > $OUT/minfo.txt
X=$OUT/bin/stag4dns_rdefault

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
mknml() {   # mknml <dir> <nstep>
  python3 $S4/tools/nml_set.py $RUN/input.nml $1/input.nml time:nstep=$2 "init:restart_file='$RF'" \
    "output:data_dir='data'" output:iout_restart=0 output:iout_save_stats=0 output:iout_samples=0 \
    output:tout_samples=0.0 output:iout_field=0 output:timing=.true. output:timing_sync=.true. \
    parallel:mom_cuf=.false. parallel:scal_cuf=.false. parallel:proj_cuf=.false. parallel:mom_cuf_u2=.false.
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

{
echo "stag4dns profile, job ${SLURM_JOB_ID:-}, $(date), node $(hostname)"
echo "stag4dns $(cd $S4 && git log -1 --format='%h %s' 2>/dev/null)"
echo "run directory $RUN"
nvidia-smi --query-gpu=name,memory.total,clocks.max.sm,clocks.max.mem --format=csv,noheader | head -1
echo "$CUFMSG"
[ -n "$XC" ] && grep -E 'mom_._kernel|scal_kernel|mod_cuf' $OUT/build_cuf.log | grep -iE 'regist|spill|smem|shared' | head -5
} > $SUM

# ---- 1. Nsight Systems: NSTEP_NSYS steps, kernel time summary of rank 0
if [ -n "$NSYS" ]; then
  echo "== Nsight Systems, $NSTEP_NSYS steps"
  cd $OUT/nsys
  export PROF="$NSYS profile -o $OUT/nsys/rank0 --force-overwrite true -t cuda,openacc,nvtx --sample=none --cpuctxsw=none"
  srun --mpi=pmix env $NCCL_TASK_ENV NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT $OUT/rank0.sh $X > run.log 2>&1
  echo "  exit code $?; $OUT/nsys/run.log"
  {
  echo; echo "==================== 1. stag4dns timers ($NSTEP_NSYS steps, under Nsight Systems) ===================="
  sed -n '/wall-clock time per time step:/,$p' run.log | grep -v '^NCCL version\|NCCL INFO'
  echo; echo "---- GPUs of the ranks and NCCL transports between them (NCCL_DEBUG=INFO in this run)"
  grep -E '^ rank [0-9]+ on ' run.log
  grep -E 'NCCL INFO (NCCL version|Channel [0-9]+/[0-9]+ : )' run.log | grep -oE 'NCCL version [^ ]+|via [A-Za-z0-9/_]+' | sort | uniq -c
  grep -E 'NCCL INFO .*(P2P|SHM|NVLS|cuMem|CUMEM|NVLink|nvlink|isolated|P2P is disabled)' run.log | grep -v 'Channel [0-9]' | sed 's/^.*NCCL INFO //' | sort -u | head -12
  echo; echo "==================== 2. GPU kernels of rank 0 (Nsight Systems, $NSTEP_NSYS steps) ===================="
  if [ -f rank0.nsys-rep ]; then
    # report names of recent nsys versions, else the older ones
    K=$($NSYS stats -q -r cuda_gpu_kern_sum rank0.nsys-rep 2>/dev/null)
    [ -n "$K" ] || K=$($NSYS stats -q -r gpukernsum rank0.nsys-rep 2>&1)
    echo "$K" | head -60
    # (stderr of the stats calls in stats.err, shown when a report comes out empty)
    : > stats.err
    K=$($NSYS stats -q -r cuda_gpu_mem_time_sum rank0.nsys-rep 2>>stats.err)
    [ -n "$K" ] || K=$($NSYS stats -q -r gpumemtimesum rank0.nsys-rep 2>>stats.err)
    [ -n "$K" ] || K="(no memops report; stats.err:)"$'\n'"$(tail -5 stats.err)"
    echo; echo "$K" | head -20
    echo; echo "---- GPU timeline of rank 0: idle time, overlap of streams, what the NCCL kernels follow"
    $NSYS stats -q -r cuda_gpu_trace -f csv rank0.nsys-rep > gputrace.csv 2>>stats.err \
      || $NSYS stats -q -r gputrace -f csv rank0.nsys-rep > gputrace.csv 2>>stats.err
    python3 $S4/tools/nsys_gaps.py gputrace.csv mom_core || \
      { echo "(timeline analysis failed; gputrace.csv: $(wc -c < gputrace.csv) bytes, first line:"; \
        head -c 300 gputrace.csv | head -2; echo "stats.err:"; tail -5 stats.err; echo ")"; }
    echo; echo "---- what rank 0 does on the host while its GPU is idle"
    [ -f rank0.sqlite ] || $NSYS export --type sqlite -o rank0.sqlite rank0.nsys-rep > /dev/null 2>&1
    python3 $S4/tools/nsys_idle.py rank0.sqlite mom_core 20 || echo "(idle analysis failed)"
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

# ---- 2. Nsight Compute: the main kernels of one step
if [ -n "$NCU" ]; then
  echo "== Nsight Compute, set $NCU_SET, $NCU_COUNT launches of: $KERNELS"
  cd $OUT/ncu
  export PROF="$NCU --set $NCU_SET -k regex:$KERNELS -c $NCU_COUNT --import-source no -f -o $OUT/ncu/rank0"
  srun --mpi=pmix env $NCCL_TASK_ENV $OUT/rank0.sh $X > run.log 2>&1
  echo "  exit code $?; $OUT/ncu/run.log"
  {
  echo; echo "==================== 3. main kernels (Nsight Compute, rank 0, $NPTS points per rank) ===================="
  if [ -f rank0.ncu-rep ]; then
    $NCU -i rank0.ncu-rep --page raw --csv --metrics $M > metrics.csv 2> metrics.err
    python3 $S4/tools/ncu_summary.py metrics.csv $NPTS || { echo "(summary failed)"; head -5 metrics.err; }
    $NCU -i rank0.ncu-rep --page details > $OUT/ncu_details.txt 2>&1
    # stall reasons and instruction/load counts of the momentum kernels (first launch of each)
    $NCU -i rank0.ncu-rep --page raw --csv > raw_all.csv 2> raw_all.err
    echo; echo "---- momentum kernels: warp stall reasons, instructions and loads per point (tools/ncu_stalls.py)"
    python3 $S4/tools/ncu_stalls.py raw_all.csv "${STALL_KERNELS:-mom_core}" $NPTS || { echo "(failed)"; head -3 raw_all.err; }
    echo; echo "---- per kernel: launch, occupancy and speed-of-light sections (all: $OUT/ncu_details.txt)"
    grep -E '^  [A-Za-z_].*\(|Section: (GPU Speed Of Light|Launch Statistics|Occupancy)|Duration|DRAM Throughput|Memory Throughput|Compute \(SM\) Throughput|Registers Per Thread|Block Size|Achieved Occupancy|Theoretical Occupancy|Block Limit Registers|Shared Memory Configuration Size|L1/TEX Hit Rate|L2 Hit Rate|  (OPT|WRN) ' \
      $OUT/ncu_details.txt | cut -c1-160 | head -400
  else
    echo "no report: see $OUT/ncu/run.log"
    grep -iE 'ERR_NVGPUCTRPERM|permission|==ERROR==|==WARNING==' run.log | sort -u | head -10
  fi
  } >> $SUM
fi

# ---- compiler information of the kernels
{
echo; echo "==================== 4. compiler (-Minfo=accel) of the main routines ===================="
awk '/^(mom_core|momentum_rhs|rk_update|scalar_rhs|helmholtz_y|helmholtz_oop|helmholtz_oop2|correct_vel|add_halo_xz|divergence|project_incremental|shift_u|band_solve|band_solve_s|transpose_y_to_s|transpose_s_to_y):/{p=1} /^[a-z_0-9]+:$/{if(!($0 ~ /^(mom_core|momentum_rhs|rk_update|scalar_rhs|helmholtz_y|helmholtz_oop|helmholtz_oop2|correct_vel|add_halo_xz|divergence|project_incremental|shift_u|band_solve|band_solve_s|transpose_y_to_s|transpose_s_to_y):/))p=0} p' $OUT/minfo.txt | head -250
} >> $SUM

# ---- 5. variants of the momentum kernels: register limit x loop order (Nsight Compute, metrics only)
if [ -n "$NCU" ] && [ -n "$MAXREGS" ] && [ -n "$LOOPS" ]; then
  {
  echo; echo "==================== 5. momentum kernel variants (Nsight Compute, rank 0, $VAR_COUNT launches of $VAR_KERNELS) ===================="
  echo "(times under Nsight Compute, clocks locked to base: compare the variants with each other)"
  } >> $SUM
  for r in $MAXREGS; do for z in $LOOPS; do
    V=$OUT/var_r${r}_${z//[.=,]/}; mkdir -p $V/data; cd $V
    mknml $V 1
    # all loop items set, so that none of the variant is taken from input.nml
    case ,$z, in *,kchunk=*) zz="parallel:zmarch=.false." ;; *) zz="parallel:kchunk=0" ;; esac
    case ,$z, in *,mom_split=*) ;; *) zz="$zz parallel:mom_split=.false." ;; esac
    case ,$z, in *,mom_cuf=*) ;; *) zz="$zz parallel:mom_cuf=.false." ;; esac
    case ,$z, in *,mom_cuf_u2=*) ;; *) zz="$zz parallel:mom_cuf_u2=.false." ;; esac
    B=$OUT/bin/stag4dns_r$r
    case ,$z, in *,mom_cuf=.true.,*)
      [ -n "$XC" ] || { echo "== variant $z skipped (no CUF build)"; continue; }
      B=$XC ;;
    esac
    case ,$z, in *,mom_cuf_u2=.true.,*) B=$XU2 ;; esac
    for it in ${z//,/ }; do zz="$zz parallel:$it"; done
    python3 $S4/tools/nml_set.py $V/input.nml $V/input.nml $zz
    echo "== variant RHS_MAXREG=$r $z"
    # CUDA Fortran variant: also the full section set, for its stall reasons
    if [ $B = "$XC" ] || [ $B = "$XU2" ]; then
      export PROF="$NCU --set full --metrics $M -k regex:$VAR_KERNELS -c $VAR_COUNT --import-source no -f -o $V/rank0"
    else
      export PROF="$NCU --metrics $M -k regex:$VAR_KERNELS -c $VAR_COUNT -f -o $V/rank0"
    fi
    srun --mpi=pmix env $NCCL_TASK_ENV $OUT/rank0.sh $B > run.log 2>&1
    echo "  exit code $?; $V/run.log"
    {
    echo; echo "---- RHS_MAXREG=$r (0: no limit), $z $([ $B = "$XC" ] && echo '(CUF=1 build, default register limit)')$([ $B = "$XU2" ] && [ $B != "$XC" ] && echo "(CUF=1 build$U2LAB)")"
    grep 'mom_cuf' run.log
    echo "compiled with: $(grep -o '\-gpu=[^ ]*' $OUT/build_r$r.log 2>/dev/null | sort -u | tr '\n' ' ')"
    if [ -f rank0.ncu-rep ]; then
      $NCU -i rank0.ncu-rep --page raw --csv --metrics $M > metrics.csv 2> metrics.err
      python3 $S4/tools/ncu_summary.py metrics.csv $NPTS | head -n -3 || echo "(summary failed)"
      if [ $B = "$XC" ] || [ $B = "$XU2" ]; then
        $NCU -i rank0.ncu-rep --page raw --csv > raw_all.csv 2> raw_all.err
        python3 $S4/tools/ncu_stalls.py raw_all.csv 'mod_cuf' $NPTS || { echo "(stalls failed)"; head -3 raw_all.err; }
        $NCU -i rank0.ncu-rep --page details > details.txt 2>&1
        for kn in mom_u_kernel mom_u2_kernel mom_v_kernel mom_w_kernel; do
          grep -q $kn details.txt || continue
          echo "  $kn:"
          grep -A200 $kn details.txt | grep -E 'Registers Per Thread|Static Shared|Achieved Occupancy|Theoretical Occupancy|Local Memory' | head -5
        done
      fi
    else
      echo "no report: see $V/run.log"; grep -iE 'error|==ERROR==' run.log | sort -u | head -5
    fi
    } >> $SUM
  done; done
fi

# ---- 6. pieces of the slab transposes (tr_chunks): timers of short runs without profiler
if [ -n "$TR_CHUNKS" ]; then
  {
  echo; echo "==================== 6. slab transposes in tr_chunks pieces ($NSTEP_TR steps each, no profiler) ===================="
  printf '%-10s %12s %12s %12s\n' tr_chunks "s/step" "transpose" "projection"
  } >> $SUM
  for t in $TR_CHUNKS; do
    V=$OUT/tr_$t; mkdir -p $V/data; cd $V
    mknml $V $NSTEP_TR
    python3 $S4/tools/nml_set.py $V/input.nml $V/input.nml parallel:tr_chunks=$t
    echo "== tr_chunks=$t"
    srun --mpi=pmix env $NCCL_TASK_ENV $X > run.log 2>&1
    echo "  exit code $?; $V/run.log"
    st=$(awk '/wall-clock time per time step:/{print $(NF-1); exit}' run.log)
    tr=$(awk '$1=="poisson:transpose"{print $6}' run.log | tail -1)
    pr=$(awk '$1=="projection"{print $6}' run.log | tail -1)
    printf '%-10s %12s %12s %12s\n' $t "${st:-failed}" "$tr" "$pr" >> $SUM
  done
  {
  echo "(transpose, projection: s per step, average over the ranks)"
  echo "last log line of each run (must agree up to round-off):"
  for t in $TR_CHUNKS; do echo "  tr_chunks=$t: $(grep -E '^ +step +[0-9]+ +t = ' $OUT/tr_$t/run.log | tail -1)"; done
  } >> $SUM
fi

# ---- 7. momentum kernels in one or two kernels per component (mom_split): timers of short runs
if [ -n "$MOM_SPLIT" ]; then
  {
  echo; echo "==================== 7. momentum kernels: mom_split, mom_cuf ($NSTEP_TR steps each, no profiler) ===================="
  printf '%-10s %12s %12s\n' mom_split "s/step" "rhs"
  } >> $SUM
  for t in $MOM_SPLIT; do
    V=$OUT/split_${t//./}; mkdir -p $V/data; cd $V
    mknml $V $NSTEP_TR
    python3 $S4/tools/nml_set.py $V/input.nml $V/input.nml parallel:mom_split=$t
    echo "== mom_split=$t"
    srun --mpi=pmix env $NCCL_TASK_ENV $X > run.log 2>&1
    echo "  exit code $?; $V/run.log"
    st=$(awk '/wall-clock time per time step:/{print $(NF-1); exit}' run.log)
    rh=$(awk '$1=="rhs"{print $6}' run.log | tail -1)
    printf '%-10s %12s %12s\n' $t "${st:-failed}" "$rh" >> $SUM
  done
  if [ -n "$XC" ]; then
    # CUDA Fortran kernels of the momentum equations (CUF=1 build, mom_cuf_eqs = uvw)
    V=$OUT/split_cuf; mkdir -p $V/data; cd $V
    mknml $V $NSTEP_TR
    python3 $S4/tools/nml_set.py $V/input.nml $V/input.nml parallel:mom_split=.false. parallel:mom_cuf=.true.
    echo "== mom_cuf=.true."
    srun --mpi=pmix env $NCCL_TASK_ENV $XC > run.log 2>&1
    echo "  exit code $?; $V/run.log"
    st=$(awk '/wall-clock time per time step:/{print $(NF-1); exit}' run.log)
    rh=$(awk '$1=="rhs"{print $6}' run.log | tail -1)
    printf '%-10s %12s %12s\n' mom_cuf "${st:-failed}" "$rh" >> $SUM
  fi
  {
  echo "(rhs: s per step, average over the ranks; mom_cuf: CUF=1 build, mom_split=.false., u, v, w by CUDA)"
  echo "last log line of each run (must agree up to round-off):"
  for t in $MOM_SPLIT; do echo "  mom_split=$t: $(grep -E '^ +step +[0-9]+ +t = ' $OUT/split_${t//./}/run.log | tail -1)"; done
  if [ -n "$XC" ]; then
    echo "  mom_cuf:        $(grep -E '^ +step +[0-9]+ +t = ' $OUT/split_cuf/run.log | tail -1)"
    grep -E 'mom_cuf check|mom_._cuf|WARNING' $OUT/split_cuf/run.log | sed 's/^/  /'
  fi
  } >> $SUM
fi

# ---- 8. NCCL settings (environment only): timers of short runs, default build
if [ -n "$NCCL_TUNE" ]; then
  {
  echo; echo "==================== 8. NCCL settings ($NSTEP_TR steps each, no profiler) ===================="
  printf '%-58s %9s %11s %11s %11s\n' setting "s/step" "transpose" "halo_xz" "projection"
  } >> $SUM
  n=0
  for t in $NCCL_TUNE; do
    n=$((n+1)); V=$OUT/nccl_$n; mkdir -p $V/data; cd $V
    mknml $V $NSTEP_TR
    E=; [ $t = default ] || E=${t//,/ }
    echo "== NCCL: $t"
    srun --mpi=pmix env $NCCL_TASK_ENV $E $X > run.log 2>&1
    echo "  exit code $?; $V/run.log"
    st=$(awk '/wall-clock time per time step:/{print $(NF-1); exit}' run.log)
    tr=$(awk '$1=="poisson:transpose"{print $6}' run.log | tail -1)
    hx=$(awk '$1=="bc:halo_xz"{print $6}' run.log | tail -1)
    pr=$(awk '$1=="projection"{print $6}' run.log | tail -1)
    printf '%-58s %9s %11s %11s %11s\n' $t "${st:-failed}" "$tr" "$hx" "$pr" >> $SUM
  done
  {
  echo "(transpose, halo_xz, projection: s per step, average over the ranks)"
  echo "last log line of each run (must agree up to round-off):"
  n=0; for t in $NCCL_TUNE; do n=$((n+1)); echo "  $t: $(grep -E '^ +step +[0-9]+ +t = ' $OUT/nccl_$n/run.log | tail -1)"; done
  } >> $SUM
fi

# ---- 9. scalars: timers of short runs with NSCAL scalars, Nsight Compute of the scalar kernels
if [ -n "$NSCAL" ]; then
  {
  echo; echo "==================== 9. scalars ($NSTEP_TR steps each, no profiler; default build) ===================="
  printf '%-6s %12s %12s %12s %12s\n' nscal "s/step" "scalars" "rhs" "implicit_y"
  } >> $SUM
  for n in $NSCAL; do
    for c in acc cuf all prj pu2; do
      [ $c != acc ] && [ -z "$XC" ] && continue
      V=$OUT/scal_$n; B=$X; lab=$n
      [ $c = cuf ] && { V=$OUT/scal_${n}_cuf; B=$XC; lab="$n,cuf"; }
      [ $c = all ] && { V=$OUT/scal_${n}_all; B=$XC; lab="$n,all"; }
      [ $c = prj ] && { V=$OUT/scal_${n}_prj; B=$XC; lab="$n,prj"; }
      [ $c = pu2 ] && { V=$OUT/scal_${n}_pu2; B=$XU2; lab="$n,pu2"; }
      mkdir -p $V/data; cd $V
      mknml $V $NSTEP_TR
      python3 $S4/tools/nml_set.py $V/input.nml $V/input.nml scalars:nscal=$n
      [ $c = cuf ] && python3 $S4/tools/nml_set.py $V/input.nml $V/input.nml parallel:scal_cuf=.true.
      [ $c = all ] && python3 $S4/tools/nml_set.py $V/input.nml $V/input.nml parallel:scal_cuf=.true. \
                        parallel:mom_cuf=.true. parallel:mom_split=.false.
      [ $c = prj ] && python3 $S4/tools/nml_set.py $V/input.nml $V/input.nml parallel:scal_cuf=.true. \
                        parallel:mom_cuf=.true. parallel:mom_split=.false. parallel:proj_cuf=.true.
      [ $c = pu2 ] && python3 $S4/tools/nml_set.py $V/input.nml $V/input.nml parallel:scal_cuf=.true. \
                        parallel:mom_cuf=.true. parallel:mom_split=.false. parallel:proj_cuf=.true. \
                        parallel:mom_cuf_u2=.true.
      echo "== nscal=$n ($c)"
      srun --mpi=pmix env $NCCL_TASK_ENV $B > run.log 2>&1
      echo "  exit code $?; $V/run.log"
      st=$(awk '/wall-clock time per time step:/{print $(NF-1); exit}' run.log)
      sc=$(awk '$1=="scalars"{print $6}' run.log | tail -1)
      rh=$(awk '$1=="rhs"{print $6}' run.log | tail -1)
      iy=$(awk '$1=="implicit_y"{print $6}' run.log | tail -1)
      printf '%-6s %12s %12s %12s %12s\n' $lab "${st:-failed}" "$sc" "$rh" "$iy" >> $SUM
    done
  done
  {
  echo "(s per step, average over the ranks; without scalars see section 7, mom_split=.false.;"
  echo " n,cuf: CUF=1 build with scal_cuf=.true.; n,all: also mom_cuf=.true.; n,prj: also proj_cuf=.true.,"
  echo " all CUDA kernels, the production settings; n,pu2: also mom_cuf_u2=.true., u kernel with two rows per thread)"
  for n in $NSCAL; do
    echo "---- timers, nscal=$n"
    sed -n '/^ name /,/^ ----/p' $OUT/scal_$n/run.log | grep -v '^ ----'
    grep -E 'scalar .* not in the restart' $OUT/scal_$n/run.log | head -2
    if [ -f $OUT/scal_${n}_cuf/run.log ]; then
      echo "---- timers, nscal=$n, scal_cuf=.true."
      sed -n '/^ name /,/^ ----/p' $OUT/scal_${n}_cuf/run.log | grep -v '^ ----'
      echo "  last step: $(grep -E '^ +step +[0-9]+ +t = ' $OUT/scal_${n}_cuf/run.log | tail -1)"
      echo "  same step, OpenACC: $(grep -E '^ +step +[0-9]+ +t = ' $OUT/scal_$n/run.log | tail -1)"
      grep -E -A1 'scal_cuf check|scal_cuf_run|WARNING' $OUT/scal_${n}_cuf/run.log | sed 's/^/  /'
    fi
    if [ -f $OUT/scal_${n}_all/run.log ]; then
      echo "---- timers, nscal=$n, mom_cuf=.true., scal_cuf=.true."
      sed -n '/^ name /,/^ ----/p' $OUT/scal_${n}_all/run.log | grep -v '^ ----'
      echo "  last step: $(grep -E '^ +step +[0-9]+ +t = ' $OUT/scal_${n}_all/run.log | tail -1)"
      grep -E 'cuf check|_cuf: launch|scal_cuf_run|WARNING' $OUT/scal_${n}_all/run.log | sed 's/^/  /'
    fi
    if [ -f $OUT/scal_${n}_prj/run.log ]; then
      echo "---- timers, nscal=$n, mom_cuf=.true., scal_cuf=.true., proj_cuf=.true."
      sed -n '/^ name /,/^ ----/p' $OUT/scal_${n}_prj/run.log | grep -v '^ ----'
      echo "  last step: $(grep -E '^ +step +[0-9]+ +t = ' $OUT/scal_${n}_prj/run.log | tail -1)"
      echo "  same step, n,all: $(grep -E '^ +step +[0-9]+ +t = ' $OUT/scal_${n}_all/run.log | tail -1)"
      grep -E 'cuf check|_cuf: launch|WARNING' $OUT/scal_${n}_prj/run.log | sed 's/^/  /'
    fi
    if [ -f $OUT/scal_${n}_pu2/run.log ]; then
      echo "---- timers, nscal=$n, production settings and mom_cuf_u2=.true.$U2LAB"
      sed -n '/^ name /,/^ ----/p' $OUT/scal_${n}_pu2/run.log | grep -v '^ ----'
      echo "  last step: $(grep -E '^ +step +[0-9]+ +t = ' $OUT/scal_${n}_pu2/run.log | tail -1)"
      echo "  same step, n,prj: $(grep -E '^ +step +[0-9]+ +t = ' $OUT/scal_${n}_prj/run.log | tail -1)"
      grep -E 'cuf check|_cuf: launch|mom_cuf_u2|WARNING' $OUT/scal_${n}_pu2/run.log | sed 's/^/  /'
    fi
  done
  } >> $SUM
  if [ -n "$NCU" ]; then
    n=${NSCAL##* }
    V=$OUT/scal_ncu; mkdir -p $V/data; cd $V
    mknml $V 1
    python3 $S4/tools/nml_set.py $V/input.nml $V/input.nml scalars:nscal=$n
    SK='scalar_rhs|update_bcs_s|helmholtz|rk_update|add_buoyancy'
    export PROF="$NCU --set full --metrics $M -k regex:$SK -c 16 --import-source no -f -o $V/rank0"
    echo "== Nsight Compute, scalar kernels, nscal=$n"
    srun --mpi=pmix env $NCCL_TASK_ENV $OUT/rank0.sh $X > run.log 2>&1
    echo "  exit code $?; $V/run.log"
    {
    echo; echo "---- scalar kernels (Nsight Compute, rank 0, nscal=$n, 16 launches of $SK)"
    if [ -f rank0.ncu-rep ]; then
      $NCU -i rank0.ncu-rep --page raw --csv --metrics $M > metrics.csv 2> metrics.err
      python3 $S4/tools/ncu_summary.py metrics.csv $NPTS | head -n -3 || echo "(summary failed)"
      $NCU -i rank0.ncu-rep --page raw --csv > raw_all.csv 2> raw_all.err
      python3 $S4/tools/ncu_stalls.py raw_all.csv scalar_rhs $NPTS || echo "(stalls failed)"
    else
      echo "no report: see $V/run.log"; grep -iE 'error|==ERROR==' run.log | sort -u | head -5
    fi
    } >> $SUM
    if [ -n "$XC" ]; then
      V=$OUT/scal_ncu_cuf; mkdir -p $V/data; cd $V
      mknml $V 1
      python3 $S4/tools/nml_set.py $V/input.nml $V/input.nml scalars:nscal=$n parallel:scal_cuf=.true.
      export PROF="$NCU --set full --metrics $M -k regex:scal_kernel -c 8 --import-source no -f -o $V/rank0"
      echo "== Nsight Compute, scal_kernel (scal_cuf), nscal=$n"
      srun --mpi=pmix env $NCCL_TASK_ENV $OUT/rank0.sh $XC > run.log 2>&1
      echo "  exit code $?; $V/run.log"
      {
      echo; echo "---- CUDA Fortran scalar kernel scal_kernel (Nsight Compute, rank 0, nscal=$n, 8 launches)"
      if [ -f rank0.ncu-rep ]; then
        $NCU -i rank0.ncu-rep --page raw --csv --metrics $M > metrics.csv 2> metrics.err
        python3 $S4/tools/ncu_summary.py metrics.csv $NPTS | head -n -3 || echo "(summary failed)"
        $NCU -i rank0.ncu-rep --page raw --csv > raw_all.csv 2> raw_all.err
        python3 $S4/tools/ncu_stalls.py raw_all.csv scal_kernel $NPTS || echo "(stalls failed)"
        $NCU -i rank0.ncu-rep --page details 2>&1 | grep -A200 'scal_kernel' | \
          grep -E 'Registers Per Thread|Static Shared|Achieved Occupancy|Theoretical Occupancy' | head -4
      else
        echo "no report: see $V/run.log"; grep -iE 'error|==ERROR==' run.log | sort -u | head -5
      fi
      } >> $SUM
    fi
  fi
fi

# ---- 10. register limit of the y-solves (IMPL_MAXREG): all CUDA kernels, NSCAL scalars; timers of short
#      runs and Nsight Compute of the helmholtz kernels
if [ -n "$IMPLB" ]; then
  n=${NSCAL##* }; n=${n:-0}
  {
  echo; echo "==================== 10. y-solves: register limit (IMPL_MAXREG; CUF=1, mom_cuf, scal_cuf, nscal=$n; $NSTEP_TR steps) ===================="
  printf '%-6s %12s %12s %12s %12s\n' limit "s/step" "implicit_y" "scalars" "step"
  } >> $SUM
  for r in 0 $IMPLB; do
    B=$OUT/bin/stag4dns_impl$r; [ $r = 0 ] && B=$XC
    V=$OUT/impl_$r; mkdir -p $V/data; cd $V
    mknml $V $NSTEP_TR
    python3 $S4/tools/nml_set.py $V/input.nml $V/input.nml scalars:nscal=$n parallel:scal_cuf=.true. \
      parallel:mom_cuf=.true. parallel:mom_split=.false.
    echo "== IMPL_MAXREG=$r"
    srun --mpi=pmix env $NCCL_TASK_ENV $B > run.log 2>&1
    echo "  exit code $?; $V/run.log"
    st=$(awk '/wall-clock time per time step:/{print $(NF-1); exit}' run.log)
    iy=$(awk '$1=="implicit_y"{print $6}' run.log | tail -1)
    sc=$(awk '$1=="scalars"{print $6}' run.log | tail -1)
    sp=$(awk '$1=="step"{print $6}' run.log | tail -1)
    printf '%-6s %12s %12s %12s %12s\n' $r "${st:-failed}" "$iy" "$sc" "$sp" >> $SUM
  done
  {
  echo "(limit 0: no limit; s per step, average over the ranks; scalars includes their y-solves)"
  echo "last log line of each run (must agree exactly: the limit does not change the arithmetic):"
  for r in 0 $IMPLB; do echo "  $r: $(grep -E '^ +step +[0-9]+ +t = ' $OUT/impl_$r/run.log | tail -1)"; done
  } >> $SUM
  if [ -n "$NCU" ]; then
    for r in 0 $IMPLB; do
      B=$OUT/bin/stag4dns_impl$r; [ $r = 0 ] && B=$XC
      V=$OUT/impl_ncu_$r; mkdir -p $V/data; cd $V
      mknml $V 1
      python3 $S4/tools/nml_set.py $V/input.nml $V/input.nml scalars:nscal=$n parallel:scal_cuf=.true. \
        parallel:mom_cuf=.true. parallel:mom_split=.false.
      export PROF="$NCU --metrics $M -k regex:helmholtz -c 6 -f -o $V/rank0"
      echo "== Nsight Compute, helmholtz kernels, IMPL_MAXREG=$r"
      srun --mpi=pmix env $NCCL_TASK_ENV $OUT/rank0.sh $B > run.log 2>&1
      echo "  exit code $?; $V/run.log"
      {
      echo; echo "---- helmholtz kernels, IMPL_MAXREG=$r (Nsight Compute, rank 0, 6 launches)"
      if [ -f rank0.ncu-rep ]; then
        $NCU -i rank0.ncu-rep --page raw --csv --metrics $M > metrics.csv 2> metrics.err
        python3 $S4/tools/ncu_summary.py metrics.csv $NPTS | head -n -3 || echo "(summary failed)"
      else
        echo "no report: see $V/run.log"; grep -iE 'error|==ERROR==' run.log | sort -u | head -5
      fi
      } >> $SUM
    done
  fi
fi

# ---- 11. projection kernels (proj_cuf): Nsight Compute of 1-step runs of the CUF=1 build, rank 0, for the
#      tile heights in PROJ_TYS (default 8, the default of proj_cuf_ty): the CUDA kernels div_kernel(8),
#      corr_kernel(8) and the
#      OpenACC kernels of the projection (the first call of each CUDA kernel also runs the OpenACC code,
#      for the check)
if [ -n "$NCU" ] && [ -n "$XC" ]; then
  echo >> $SUM; echo "==================== 11. projection kernels, proj_cuf=.true. (Nsight Compute, rank 0, 1 step) ====================" >> $SUM
  for t in ${PROJ_TYS:-8}; do
    V=$OUT/proj_ncu_$t; mkdir -p $V/data; cd $V
    mknml $V 1
    python3 $S4/tools/nml_set.py $V/input.nml $V/input.nml parallel:proj_cuf=.true. parallel:proj_cuf_ty=$t
    PK='div_kernel|corr_kernel|divergence|correct_vel|usum_acc|proj_correct|corr_acc|add_halo_xz|halo'
    export PROF="$NCU --metrics $M -k regex:$PK -c 40 -f -o $V/rank0"
    echo "== Nsight Compute, projection kernels (proj_cuf, proj_cuf_ty=$t)"
    srun --mpi=pmix env $NCCL_TASK_ENV $OUT/rank0.sh $XC > run.log 2>&1
    echo "  exit code $?; $V/run.log"
    {
    echo; echo "---- proj_cuf_ty=$t"
    grep -E 'proj_cuf|WARNING' run.log | grep -v '==WARNING== Backing up'
    if [ -f rank0.ncu-rep ]; then
      $NCU -i rank0.ncu-rep --page raw --csv --metrics $M > metrics.csv 2> metrics.err
      python3 $S4/tools/ncu_summary.py metrics.csv $NPTS | head -n -3 || echo "(summary failed)"
    else
      echo "no report: see $V/run.log"; grep -iE 'error|==ERROR==' run.log | sort -u | head -5
    fi
    } >> $SUM
  done
fi

# ---- 12. exchange bandwidth between the GPUs (tools/p2p_bench.c): NCCL send/receive as in the slab
#      transposes against direct copies into the other GPUs (CUDA IPC, copy engines) and a copy within a GPU
P2P_MB=${P2P_MB-2016 504 126}
if [ -n "$P2P_MB" ]; then
  echo >> $SUM; echo "==================== 12. GPU exchange bandwidth (tools/p2p_bench.c, all-to-all of 4 ranks) ====================" >> $SUM
  PB=$OUT/bin/p2p_bench
  if mpicc -O2 -cuda -cudalib=nccl $S4/tools/p2p_bench.c -o $PB > $OUT/build_p2p.log 2>&1 || \
     { mpicc -O2 -c $S4/tools/p2p_bench.c -o $OUT/p2p_bench.o && \
       mpifort -cuda -cudalib=nccl -Mnomain $OUT/p2p_bench.o -o $PB; } >> $OUT/build_p2p.log 2>&1; then
    mkdir -p $OUT/p2p; cd $OUT/p2p
    echo "== p2p_bench $P2P_MB"
    srun --mpi=pmix env $NCCL_TASK_ENV $PB $P2P_MB > run.log 2>&1
    echo "  exit code $?; $OUT/p2p/run.log"
    { grep -vE '^ *$' run.log | grep -vE 'NCCL INFO' | head -40; } >> $SUM
  else
    { echo "build of p2p_bench FAILED ($OUT/build_p2p.log):"; tail -20 $OUT/build_p2p.log; } >> $SUM
  fi
fi

echo "done: send $SUM"
