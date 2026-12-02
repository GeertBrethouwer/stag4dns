#!/bin/bash
# Verification suite (CPU build).  Usage: bash tests/run_tests.sh [--long]   (from the stag4dns directory)
#   --long: also the Rayleigh-Benard onset (three runs, a few minutes)
set -e
LONG=0; [ "$1" = "--long" ] && LONG=1
MPIRUN=${MPIRUN:-"mpirun --oversubscribe"}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
make -s stag4dns tests
WORK=$(mktemp -d)
X=$ROOT/stag4dns; T=$ROOT/tools
echo "== 1. y-operators: order of accuracy, BVP convergence =="
(cd $WORK && $MPIRUN -np 1 $ROOT/test_ops)
echo "== 2. convective, viscous and scalar terms vs analytic fields =="
$MPIRUN -np 1 ./test_conv
echo "== 3. Poisson solver = exact inverse of Div*Grad, several decompositions =="
for cfg in "1 1 1" "2 2 1" "2 1 2" "4 2 2" "4 1 4"; do set -- $cfg; $MPIRUN -np $1 ./test_poisson $2 $3 | tr '\n' ' '; echo; done
echo "== 4. kinetic-energy and scalar-variance conservation of the convective operators =="
$MPIRUN -np 1 ./test_energy
case_dir() { rm -rf $WORK/$1; cp -r $ROOT/examples/$1 $WORK/$1; cd $WORK/$1; }
echo "== 5. TS wave Re = 5000, alpha = 1.12 (HiCHAN's test case; explicit) =="
case_dir ts_wave
python3 $T/os_mode.py --re 5000 --alpha 1.12 --ny 65 --grid tanh --galpha 4.0 -o mode.in > /dev/null
$MPIRUN -np 1 $X > run.log; python3 $T/check_mode.py
echo "== 6. growing TS wave Re = 7500, alpha = 1 (implicit viscous terms, 2x2 ranks) =="
case_dir ts_wave_7500
sed -i 's/nz = 4,/nz = 8,/' input.nml
python3 $T/os_mode.py --re 7500 --alpha 1.0 --ny 65 --grid tanh --galpha 3.0 -o mode.in > /dev/null
$MPIRUN -np 4 $X > run.log; python3 $T/check_mode.py
echo "== 7. five laminar scalars, Dirichlet/Neumann/sources, theta = 0, 0.5, 1 (HiCHAN's input) =="
case_dir scalar_check
$MPIRUN -np 1 $X > run.log; python3 check.py
echo "== 8. natural convection in a vertical channel, active scalar (HiCHAN's input and check.py) =="
case_dir vertical_channel
$MPIRUN -np 1 $X > run.log; python3 check.py
echo "== 9. passive-scalar eigenmode in Poiseuille flow, Pe = 500 =="
case_dir scalar_mode
python3 $T/os_smode.py --pe 500 --alpha 1.0 --ny 65 --grid tanh --galpha 3.0 -o smode.in > /dev/null
$MPIRUN -np 1 $X > run.log; python3 $T/check_smode.py
echo "== 10. laminar start-up, implicit viscous terms at dt = 500 x the explicit limit =="
case_dir startup
$MPIRUN -np 1 $X > run.log; python3 check.py
if [ $LONG = 1 ]; then
  echo "== 11. onset of Rayleigh-Benard convection (HiCHAN's input and check.py): Ra_c = 1707.76 =="
  case_dir rayleigh_benard
  python3 check.py $X "$MPIRUN -np 1"
fi
echo "work directory: $WORK"
