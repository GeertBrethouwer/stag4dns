#!/usr/bin/env python3
"""
Evaluate a stag4dns passive-scalar eigenmode run (sc_init='mode', laminar Poiseuille base flow).
Reads log_scalar.out (column 6: 0.5<theta'^2>), scmode.dat, input.nml and restart_s.bin; reports the
variance decay rate against 2*alpha*c_i and the phase speed c_r.  Run in the case directory.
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
    head = open('scmode.dat').readline().split()
    alpha, cr, ci = float(head[0]), float(head[1]), float(head[2])
    co = np.loadtxt('scmode.dat', skiprows=1)
    at = co[:, 0] + 1j * co[:, 1]
    ref = 2 * alpha * ci
    a = np.loadtxt('log_scalar.out')
    t, var = a[:, 1], a[:, 5]
    rate = np.polyfit(t, np.log(var), 1)[0]
    print(f"variance decay rate : {rate:.7f}   eigenvalue {ref:.7f}   error {100*(rate-ref)/ref:+.3f} %")
    T = float(open('restart.hdr').read().split()[1])
    s = np.fromfile('restart_s.bin').reshape((nz, ny, nx))
    eta = (np.arange(1, ny + 1) - 0.5) / ny
    yc = 0.5 * ly * (1 + np.tanh(g * (2 * eta - 1)) / np.tanh(g)) if g > 1e-8 else ly * eta
    j = ny // 3
    x = (np.arange(1, nx + 1) - 0.5) * (2 * np.pi / alpha) / nx
    m1 = np.sum(s[0, j - 1, :] * np.exp(-1j * alpha * x))
    ph0 = np.angle(np.polynomial.chebyshev.chebval(yc[j - 1] / (0.5 * ly) - 1, at))
    dphi = np.angle(m1) - ph0
    k = np.round((-alpha * cr * T - dphi) / (2 * np.pi))
    crn = -(dphi + 2 * np.pi * k) / (alpha * T)
    print(f"phase speed c_r     : {crn:.7f}   eigenvalue {cr:.7f}   error {100*(crn-cr)/cr:+.4f} %")


if __name__ == '__main__':
    main()
