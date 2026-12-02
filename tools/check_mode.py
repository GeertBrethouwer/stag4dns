#!/usr/bin/env python3
"""
Growth rate of a Fourier mode from data/log.dat (column 10, E_mode, with mode_log_kx/mode_log_kz in &output),
compared with the Orr-Sommerfeld value in mode.in.info (tools/os_mode.py) or given with --omega.
    python3 check_mode.py [--log data/log.dat] [--info mode.in.info] [--omega OMEGA_I] [--tmin T]
"""
import argparse
import numpy as np

p = argparse.ArgumentParser()
p.add_argument('--log', default='data/log.dat')
p.add_argument('--info', default='mode.in.info')
p.add_argument('--omega', type=float, default=None)
p.add_argument('--tmin', type=float, default=1.0)
a = p.parse_args()
wi = a.omega
if wi is None:
    wi = float(dict(l.split() for l in open(a.info))['omega_i'])
d = np.loadtxt(a.log)
t, e = d[:, 1], d[:, 9]
m = t > a.tmin
g = np.polyfit(t[m], np.log(e[m]), 1)[0] / 2
print('omega_i code = %.8e   Orr-Sommerfeld = %.8e   rel. error = %.2e' % (g, wi, abs(g - wi) / abs(wi)))
