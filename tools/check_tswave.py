#!/usr/bin/env python3
"""
Evaluate a stag4dns Tollmien-Schlichting run (run in the case directory).
Reads log.out (perturbation energy, column 9), tswave.dat (Orr-Sommerfeld
eigenvalue and eigenfunction), input.nml and the final restart_v.bin, and reports
  * the energy growth rate (fit of ln E' vs t) against 2*alpha*c_i
  * the phase speed c_r from the phase of the alpha-mode of v at a fixed y
usage: python3 check_tswave.py
"""
import re
import numpy as np


def nml(name, txt, cast=float):
    m = re.search(r'\b' + name + r'\s*=\s*([^,\n/]+)', txt)
    return cast(m.group(1).strip().strip("'")) if m else None


def main():
    txt = '\n'.join(l.split('!')[0] for l in open('input.nml'))
    nx, ny, nz = (nml(k, txt, int) for k in ('nx', 'ny', 'nz'))
    ly, g = nml('ly', txt), nml('gamma_y', txt)
    head = open('tswave.dat').readline().split()
    alpha, cr, ci, N = float(head[0]), float(head[1]), float(head[2]), int(head[3])
    co = np.loadtxt('tswave.dat', skiprows=1)
    av = co[:, 0] + 1j * co[:, 1]
    ref = 2 * alpha * ci

    a = np.loadtxt('log.out')
    t, ep = a[:, 1], a[:, 8]
    rate = np.polyfit(t, np.log(ep), 1)[0]
    print(f"energy growth rate : {rate:.6f}   Orr-Sommerfeld {ref:.6f}   error {100*(rate-ref)/ref:+.3f} %")
    print(f"max |div|          : {a[:,6].max():.2e}")

    try:
        T = float(open('restart.hdr').read().split()[1])
        v = np.fromfile('restart_v.bin').reshape((nz, ny, nx))
    except OSError:
        return
    eta = np.arange(1, ny + 1) / ny
    if g > 1e-8:
        yf = 0.5 * ly * (1 + np.tanh(g * (2 * eta - 1)) / np.tanh(g))
    else:
        yf = ly * eta
    j = ny // 3                                   # a face away from walls / centre
    x = (np.arange(1, nx + 1) - 0.5) * (2 * np.pi / alpha) / nx
    m1 = np.sum(v[0, j - 1, :] * np.exp(-1j * alpha * x))
    ph0 = np.angle(np.polynomial.chebyshev.chebval(yf[j - 1] / (0.5 * ly) - 1, av))
    dphi = np.angle(m1) - ph0                    # = -alpha c_r T  (mod 2 pi)
    k = np.round((-alpha * cr * T - dphi) / (2 * np.pi))
    crn = -(dphi + 2 * np.pi * k) / (alpha * T)
    print(f"phase speed c_r    : {crn:.6f}   Orr-Sommerfeld {cr:.6f}   error {100*(crn-cr)/cr:+.4f} %"
          f"   (2pi-ambiguity resolved near c_r, window +-{np.pi/(alpha*T):.3f})")


if __name__ == '__main__':
    main()
