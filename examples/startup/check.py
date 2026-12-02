#!/usr/bin/env python3
# laminar start-up: data/stats.dat (U at t = 1) against the exact series solution
import numpy as np
re, f, t = 10.0, 0.2, 1.0
d = np.loadtxt('data/stats.dat')
y, U = d[:, 0], d[:, 1]
ex = re * f / 2 * (1 - y**2)
for n in range(1, 400, 2):
    ex -= 16 * re * f / (n * np.pi)**3 * np.sin(n * np.pi * (1 + y) / 2) * np.exp(-(n * np.pi / 2)**2 * t / re)
print('dt = 0.1 (about 500 x the explicit limit): max |U - U_exact| = %.2e   (max U = %.3f)' % (abs(U - ex).max(), ex.max()))
