#!/usr/bin/env python3
"""
Least-stable Orr-Sommerfeld mode of plane Poiseuille flow U = 1 - y^2 (Chebyshev collocation, numpy only).

Writes the eigenfunction (u, v, w) at the ny grid points of the run (the points of HiCHAN = the cell faces of
stag4dns, y from -1 to 1) in the format of init_type = 'mode' (ny lines: Re(u) Im(u) Re(v) Im(v) Re(w) Im(w)),
normalised to max|v| = 1, and prints the complex phase speed c and the growth rate omega_i = alpha c_i (the
energy of the mode evolves as exp(2 omega_i t); E_mode is column 10 of data/log.dat with mode_log_kx = 1).
The values are also written to <output>.info.  Same options as HiCHAN's tools/os_mode.py:

    python3 os_mode.py --re 7500 --alpha 1.0 --ny 65 --grid tanh --galpha 3.0 -o mode.in
Reference (Orszag 1971): Re = 7500, alpha = 1: c = 0.24989154 + 0.00223497 i
                         Re = 10000, alpha = 1: c = 0.23752649 + 0.00373967 i
"""
import argparse
import numpy as np


def cheb(n):
    x = np.cos(np.pi * np.arange(n + 1) / n)
    c = np.hstack([2, np.ones(n - 1), 2]) * (-1) ** np.arange(n + 1)
    X = np.tile(x, (n + 1, 1)).T
    dX = X - X.T
    D = np.outer(c, 1 / c) / (dX + np.eye(n + 1))
    D -= np.diag(D.sum(axis=1))
    return D, x


def grid(ny, kind, alpha, fname=None):
    """the ny grid points of HiCHAN / stag4dns"""
    if kind == 'tanh':
        xi = np.arange(ny) / (ny - 1)
        y = np.tanh(alpha * (xi - 0.5)) / np.tanh(0.5 * alpha)
    elif kind == 'uniform':
        y = np.linspace(-1, 1, ny)
    else:
        y = np.loadtxt(fname)[:ny]
    y[0], y[-1] = -1.0, 1.0
    return y


def cheb_interp(x, f, xn):
    """barycentric interpolation from the Chebyshev-Gauss-Lobatto points x to xn"""
    n = len(x) - 1
    w = (-1.0) ** np.arange(n + 1)
    w[0] *= 0.5
    w[-1] *= 0.5
    out = np.empty(len(xn), dtype=complex)
    for k, t in enumerate(xn):
        d = t - x
        if np.any(np.abs(d) < 1e-14):
            out[k] = f[np.argmin(np.abs(d))]
        else:
            q = w / d
            out[k] = np.sum(q * f) / np.sum(q)
    return out


def orr_sommerfeld(re, alpha, n):
    """least-stable mode; returns c and v, dv/dy at the Chebyshev points"""
    D, y = cheb(n)
    D2 = D @ D
    # clamped 4th derivative (Trefethen, Spectral Methods in MATLAB, p. 145): acts on the values of v,
    # v = (1-y^2) f imposes v = v' = 0 at the walls
    S = np.diag(np.hstack([0, 1 / (1 - y[1:-1] ** 2), 0]))
    D4 = (np.diag(1 - y ** 2) @ np.linalg.matrix_power(D, 4) - 8 * np.diag(y) @ np.linalg.matrix_power(D, 3)
          - 12 * D2) @ S
    D4 = D4[1:-1, 1:-1]
    D2i = D2[1:-1, 1:-1]
    yi = y[1:-1]
    I = np.eye(n - 1)
    a2 = alpha ** 2
    L2 = D2i - a2 * I
    A = (D4 - 2 * a2 * D2i + a2 ** 2 * I) / (1j * alpha * re) - np.diag(1 - yi ** 2) @ L2 - 2 * I
    c, V = np.linalg.eig(np.linalg.solve(-L2, A))
    k = np.argmax(c.imag)
    v = np.zeros(n + 1, complex)
    v[1:-1] = V[:, k]
    v /= v[np.argmax(abs(v))]
    return c[k], v, D @ v, y


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--re', type=float, default=7500.0)
    p.add_argument('--alpha', type=float, default=1.0)
    p.add_argument('--ny', type=int, default=65, help='grid points incl. the walls (as in input.nml)')
    p.add_argument('--grid', default='tanh', choices=['tanh', 'uniform', 'file'])
    p.add_argument('--galpha', type=float, default=2.0, help='grid_alpha')
    p.add_argument('--grid-file', default='grid.in')
    p.add_argument('--n', type=int, default=160, help='Chebyshev polynomial degree')
    p.add_argument('-o', '--output', default='mode.in')
    a = p.parse_args()
    c, v, dv, yc = orr_sommerfeld(a.re, a.alpha, a.n)
    y = grid(a.ny, a.grid, a.galpha, a.grid_file)
    vg = cheb_interp(yc, v, y)
    ug = cheb_interp(yc, 1j * dv / a.alpha, y)      # continuity: i alpha u + dv/dy = 0
    vg[0] = vg[-1] = ug[0] = ug[-1] = 0
    with open(a.output, 'w') as f:
        for k in range(a.ny):
            f.write(f"{ug[k].real:.16e} {ug[k].imag:.16e} {vg[k].real:.16e} {vg[k].imag:.16e} 0.0 0.0\n")
    wi = a.alpha * c.imag
    with open(a.output + '.info', 'w') as f:
        f.write(f"re {a.re!r}\nalpha {a.alpha!r}\nc_r {float(c.real)!r}\nc_i {float(c.imag)!r}\nomega_i {float(wi)!r}\n")
    print(f"Re = {a.re}, alpha = {a.alpha}: c = {c.real:.8f} {c.imag:+.8f} i, omega_i = alpha c_i = {wi:.8e}")
    print(f"wrote {a.output} ({a.ny} points) and {a.output}.info")


if __name__ == '__main__':
    main()
