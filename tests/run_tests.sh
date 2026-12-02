#!/bin/bash
# Run the verification suite (CPU build).  Usage: bash tests/run_tests.sh  (from the stag4dns directory)
set -e
MPIRUN=${MPIRUN:-"mpirun --oversubscribe"}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
make -s stag4dns tests
WORK=$(mktemp -d)
echo "== 1. y-operators: order of accuracy, BVP convergence =="
(cd $WORK && $MPIRUN -np 1 $ROOT/test_ops)
echo "== 2. convective and viscous terms vs analytic fields =="
$MPIRUN -np 1 ./test_conv
echo "== 3. Poisson solver = exact inverse of Div*Grad, several decompositions =="
for cfg in "1 1 1" "2 2 1" "2 1 2" "4 2 2" "4 1 4"; do set -- $cfg; $MPIRUN -np $1 ./test_poisson $2 $3 | tr '\n' ' '; echo; done
echo "== 4. kinetic-energy conservation of the convective operator =="
$MPIRUN -np 1 ./test_energy
echo "== 5. Tollmien-Schlichting wave (Re=7500, alpha=1), 2x2 ranks =="
mkdir -p $WORK/ts && cd $WORK/ts
cp $ROOT/examples/tswave/input.nml . && sed -i 's/nz=4,/nz=8,/' input.nml
python3 $ROOT/tools/os_tswave.py 7500 1.0 160 > /dev/null
$MPIRUN -np 4 $ROOT/stag4dns > run.log
python3 $ROOT/tools/check_tswave.py
echo "== 6. implicit wall-normal diffusion: start-up flow at dt = 500x explicit limit =="
mkdir -p $WORK/startup && cd $WORK/startup
cp $ROOT/examples/startup/input.nml .
$MPIRUN -np 1 $ROOT/stag4dns > run.log
python3 - <<'PY'
import numpy as np
nu,F,L,t=0.1,0.2,2.0,1.0
a=np.loadtxt('stats.out'); y,u=a[:,0],a[:,2]
ex=F/(2*nu)*y*(L-y)
for n in range(1,400,2): ex-=4*F*L**2/(nu*np.pi**3*n**3)*np.sin(n*np.pi*y/L)*np.exp(-nu*(n*np.pi/L)**2*t)
e=abs(u-ex).max(); print("max error vs exact at t=1: %.2e  %s"%(e,"PASS" if e<2e-5 else "FAIL"))
PY
echo "== 7. passive scalar: eigenmode in laminar Poiseuille flow (Pe=500, alpha=1), 2x2 ranks =="
mkdir -p $WORK/scmode && cd $WORK/scmode
cp $ROOT/examples/scalar_mode/input.nml . && sed -i 's/nz=4,/nz=8,/' input.nml
python3 $ROOT/tools/os_scalar.py 500 1.0 128 > /dev/null
$MPIRUN -np 4 $ROOT/stag4dns > run.log
python3 $ROOT/tools/check_scmode.py
echo "work directory: $WORK"
