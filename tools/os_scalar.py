#!/usr/bin/env python3
"""
Least-damped eigenmode of a passive scalar in laminar plane Poiseuille flow U = 1 - y^2 (y in [-1,1]):
    d(theta)/dt + U d(theta)/dx = (1/Pe) Lap(theta),   theta = 0 at the walls,
    theta = Re[ that(y) exp(i alpha (x - c t)) ],  Pe = U_c h / kappa.
Eigenproblem:  c that = U that - (D^2 - alpha^2) that / (i alpha Pe).

Writes 'scmode.dat' for stag4dns (sc_init='mode'):
  line 1: alpha  c_r  c_i  N ; then N+1 lines of Chebyshev coefficients  Re(that_n) Im(that_n) 0 0
usage: python3 os_scalar.py [Pe] [alpha] [N]       (defaults 500 1.0 128)
The scalar variance decays as exp(2 alpha c_i t).
"""
import sys
import numpy as np
from os_tswave import cheb, cheb_coeffs


def main():
    Pe = float(sys.argv[1]) if len(sys.argv) > 1 else 500.0
    alpha = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
    N = int(sys.argv[3]) if len(sys.argv) > 3 else 128
    D, y = cheb(N)
    D2 = (D @ D)[1:-1, 1:-1]
    yi = y[1:-1]
    I = np.eye(N - 1)
    A = np.diag(1 - yi ** 2) - (D2 - alpha ** 2 * I) / (1j * alpha * Pe)
    c, V = np.linalg.eig(A)
    k = np.argmax(c.imag)
    th = np.zeros(N + 1, complex)
    th[1:-1] = V[:, k]
    th /= th[np.argmax(abs(th))]
    a = cheb_coeffs(th)
    with open('scmode.dat', 'w') as fh:
        fh.write(f"{alpha:.16e} {c[k].real:.16e} {c[k].imag:.16e} {N:d}\n")
        for n in range(N + 1):
            fh.write(f"{a[n].real:.16e} {a[n].imag:.16e} 0.0 0.0\n")
    print(f"Pe = {Pe}, alpha = {alpha}, N = {N}")
    print(f"least-damped eigenvalue c = {c[k].real:.10f} + {c[k].imag:.10f} i")
    print(f"variance decay rate 2*alpha*c_i = {2*alpha*c[k].imag:.10f}")
    print("wrote scmode.dat")


if __name__ == '__main__':
    main()
