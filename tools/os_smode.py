#!/usr/bin/env python3
"""
Least-damped eigenmode of a passive scalar in laminar plane Poiseuille flow U = 1 - y^2 (y in [-1, 1]):
    ds/dt + U ds/dx = 1/(Re Pr) Lap(s),   s = 0 at both walls,   s = Re[ shat(y) exp(i alpha (x - c t)) ]
Eigenproblem: c shat = U shat - (D^2 - alpha^2) shat / (i alpha Pe),  Pe = Re Pr.

Writes shat at the ny grid points (stag4dns: sinit(n) = 'mode', smode_file; ny lines Re(s) Im(s)), normalised
to max|s| = 1, and <output>.info with c and omega_i = alpha c_i (the scalar variance decays as exp(2 omega_i t)).

    python3 os_smode.py --pe 500 --alpha 1.0 --ny 65 --grid tanh --galpha 3.0 -o smode.in
"""
import argparse
import numpy as np
from os_mode import cheb, grid, cheb_interp


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--pe', type=float, default=500.0, help='Peclet number Re*Pr')
    p.add_argument('--alpha', type=float, default=1.0)
    p.add_argument('--ny', type=int, default=65)
    p.add_argument('--grid', default='tanh', choices=['tanh', 'uniform', 'file'])
    p.add_argument('--galpha', type=float, default=2.0)
    p.add_argument('--grid-file', default='grid.in')
    p.add_argument('--n', type=int, default=128)
    p.add_argument('-o', '--output', default='smode.in')
    a = p.parse_args()
    D, y = cheb(a.n)
    D2 = (D @ D)[1:-1, 1:-1]
    I = np.eye(a.n - 1)
    A = np.diag(1 - y[1:-1] ** 2) - (D2 - a.alpha ** 2 * I) / (1j * a.alpha * a.pe)
    c, V = np.linalg.eig(A)
    k = np.argmax(c.imag)
    s = np.zeros(a.n + 1, complex)
    s[1:-1] = V[:, k]
    s /= s[np.argmax(abs(s))]
    yg = grid(a.ny, a.grid, a.galpha, a.grid_file)
    sg = cheb_interp(y, s, yg)
    sg[0] = sg[-1] = 0
    with open(a.output, 'w') as f:
        for v in sg:
            f.write(f"{v.real:.16e} {v.imag:.16e}\n")
    wi = a.alpha * c[k].imag
    with open(a.output + '.info', 'w') as f:
        f.write(f"pe {a.pe!r}\nalpha {a.alpha!r}\nc_r {float(c[k].real)!r}\nc_i {float(c[k].imag)!r}\nomega_i {float(wi)!r}\n")
    print(f"Pe = {a.pe}, alpha = {a.alpha}: c = {c[k].real:.10f} {c[k].imag:+.10f} i, omega_i = {wi:.8e}")
    print(f"wrote {a.output} ({a.ny} points) and {a.output}.info")


if __name__ == '__main__':
    main()
