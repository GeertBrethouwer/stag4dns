#!/usr/bin/env python3
"""
Orr-Sommerfeld eigenmode (Tollmien-Schlichting wave) of plane Poiseuille flow
U = 1 - y^2, y in [-1, 1], Reynolds number Re = U_c h / nu.

Writes 'tswave.dat' (read by stag4dns with init_type='tswave'):
  line 1: alpha  c_r  c_i  N
  then N+1 lines: Chebyshev coefficients  Re(vhat_n) Im(vhat_n) Re(uhat_n) Im(uhat_n)
with  v'(x,y) = Re[ vhat(y) exp(i alpha x) ],  u'(x,y) = Re[ uhat(y) exp(i alpha x) ],
uhat = i vhat' / alpha (continuity), normalised to max|vhat| = 1.
The code maps y_code in [0, ly] to y = y_code/(ly/2) - 1 and scales by the amplitude.

usage: python3 os_tswave.py [Re] [alpha] [N]      (defaults 7500 1.0 160)
Reference (Orszag 1971): Re=7500, alpha=1 -> c = 0.24989154 + 0.00223497 i
"""
import sys
import numpy as np


def cheb(N):
    """Chebyshev differentiation matrix and Gauss-Lobatto points (Trefethen)."""
    x = np.cos(np.pi * np.arange(N + 1) / N)
    c = np.hstack([2, np.ones(N - 1), 2]) * (-1) ** np.arange(N + 1)
    X = np.tile(x, (N + 1, 1)).T
    dX = X - X.T
    D = np.outer(c, 1 / c) / (dX + np.eye(N + 1))
    D = D - np.diag(D.sum(axis=1))
    return D, x


def orr_sommerfeld(Re, alpha, N):
    D, y = cheb(N)
    D2 = D @ D
    # clamped 4th derivative (Trefethen, Spectral Methods in MATLAB, p.145):
    # v = (1-y^2) f imposes v = 0 and v' = 0 at the walls
    S = np.diag(np.hstack([0, 1 / (1 - y[1:-1] ** 2), 0]))
    D4 = (np.diag(1 - y ** 2) @ np.linalg.matrix_power(D, 4)
          - 8 * np.diag(y) @ np.linalg.matrix_power(D, 3) - 12 * D2) @ S
    D4 = D4[1:-1, 1:-1]
    D2i = D2[1:-1, 1:-1]
    yi = y[1:-1]
    U = np.diag(1 - yi ** 2)
    Upp = -2 * np.eye(N - 1)
    I = np.eye(N - 1)
    a2 = alpha ** 2
    # (U - c)(D2 - a2) v - U'' v = (1/(i alpha Re)) (D2 - a2)^2 v
    L2 = D2i - a2 * I
    A = (D4 - 2 * a2 * D2i + a2 ** 2 * I) / (1j * alpha * Re) - U @ L2 + Upp
    B = -L2
    c, V = np.linalg.eig(np.linalg.solve(B, A))
    k = np.argmax(c.imag)
    v = np.zeros(N + 1, complex)
    v[1:-1] = V[:, k]
    return c[k], v, y, D


def cheb_coeffs(f):
    """Chebyshev coefficients from values at Gauss-Lobatto points x_j = cos(pi j/N)."""
    N = len(f) - 1
    j = np.arange(N + 1)
    a = np.zeros(N + 1, complex)
    w = np.ones(N + 1); w[0] = w[-1] = 0.5
    for n in range(N + 1):
        a[n] = 2.0 / N * np.sum(w * f * np.cos(np.pi * n * j / N))
    a[0] *= 0.5; a[-1] *= 0.5
    return a


def main():
    Re = float(sys.argv[1]) if len(sys.argv) > 1 else 7500.0
    alpha = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
    N = int(sys.argv[3]) if len(sys.argv) > 3 else 160
    c, v, y, D = orr_sommerfeld(Re, alpha, N)
    # the clamped D4 acts on values of v itself (v = (1-y^2) f is used only
    # inside the operator), so the eigenvector holds v at the interior points
    vv = v.copy()
    vv = vv / vv[np.argmax(abs(vv))]
    u = 1j * (D @ vv) / alpha
    av, au = cheb_coeffs(vv), cheb_coeffs(u)
    with open('tswave.dat', 'w') as fh:
        fh.write(f"{alpha:.16e} {c.real:.16e} {c.imag:.16e} {N:d}\n")
        for n in range(N + 1):
            fh.write(f"{av[n].real:.16e} {av[n].imag:.16e} {au[n].real:.16e} {au[n].imag:.16e}\n")
    print(f"Re = {Re}, alpha = {alpha}, N = {N}")
    print(f"least stable eigenvalue c = {c.real:.8f} + {c.imag:.8f} i")
    print(f"amplitude growth rate alpha*c_i = {alpha*c.imag:.8f}, energy growth rate = {2*alpha*c.imag:.8f}")
    print("wrote tswave.dat")


if __name__ == '__main__':
    main()
