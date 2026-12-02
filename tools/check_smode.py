#!/usr/bin/env python3
"""
Decay rate and phase speed of a scalar eigenmode (sinit = 'mode', tools/os_smode.py) from the time samples
data/samples/restart_t*.bin/.hdr of stag4dns (tout_samples in &output), compared with smode.in.info.
    python3 check_smode.py [--samples 'data/samples/restart_t*'] [--info smode.in.info] [--scalar 1]
"""
import argparse, glob
import numpy as np

p = argparse.ArgumentParser()
p.add_argument('--samples', default='data/samples/restart_t*')
p.add_argument('--info', default='smode.in.info')
p.add_argument('--scalar', type=int, default=1)
a = p.parse_args()
info = {k: float(v) for k, v in (l.split() for l in open(a.info))}
alpha, cr, wi = info['alpha'], info['c_r'], info['omega_i']
files = sorted(set(f[:-4] for f in glob.glob(a.samples + '.hdr')))
if len(files) < 2:
    raise SystemExit('need at least two time samples (tout_samples in &output)')
T, E, PH = [], [], []
for f in files:
    lines = open(f + '.hdr').read().split('\n')
    v = lines[1].split()
    nx, ny, nz, ns = map(int, v[:4])
    lx, lz, t = float(v[4]), float(v[5]), float(v[6])
    nc = ny - 1
    q = 3 + a.scalar                                   # u, v, w, p, s1, ...
    s = np.fromfile(f + '.bin', dtype=np.float64, count=nx * nc * nz, offset=8 * nx * nc * nz * q)
    s = s.reshape(nz, nc, nx)                          # Fortran (nx, nc, nz)
    x = (np.arange(nx) + 0.5) * lx / nx
    c = (s * np.exp(-1j * alpha * x)).mean(axis=2).mean(axis=0)   # mode coefficient per cell
    T.append(t); E.append(np.sum(np.abs(c) ** 2)); PH.append(np.angle(c[nc // 3]))
T, E, PH = map(np.array, (T, E, PH))
rate = np.polyfit(T, np.log(E), 1)[0] / 2
dph = np.unwrap(PH)
crn = -np.polyfit(T, dph, 1)[0] / alpha
# the phase may be unwrapped by multiples of 2 pi between samples: take the branch nearest to c_r
dt = np.diff(T).mean()
k = np.round((cr - crn) * alpha * dt / (2 * np.pi))
crn = crn + k * 2 * np.pi / (alpha * dt)
print('decay rate omega_i: code %.8e   eigenvalue %.8e   rel. error %.2e' % (rate, wi, abs(rate - wi) / abs(wi)))
print('phase speed c_r   : code %.8f   eigenvalue %.8f   rel. error %.2e' % (crn, cr, abs(crn - cr) / cr))
