#!/usr/bin/env python3
# compare the five scalars of the laminar scalar test with their exact steady solutions:
#   S1, S2 = re*pr/2 (1 - y^2) = 2.5 (1 - y^2);  S3, S4 = 0.5 (y - 1);  S5 = 0.2 y
# (data/stats.dat: y, 11 flow columns, then S, ss, us, vs, ws per scalar) and the wall gradients in the last
# 10 columns of data/log.dat (dS/dy at the bottom and top wall): 5,-5 | 5,-5 | 0.5,0.5 | 0.5,0.5 | 0.2,0.2
# (HiCHAN's input comment lists -5,5 for S1, S2; dS/dy of 2.5(1-y^2) is +5 at y = -1)
import numpy as np
d = np.loadtxt('data/stats.dat')
y = d[:, 0]
ex = [2.5 * (1 - y**2), 2.5 * (1 - y**2), 0.5 * (y - 1), 0.5 * (y - 1), 0.2 * y]
for n in range(5):
    S = d[:, 12 + 5 * n]
    print('S%d: max |S - S_exact| = %.2e   (max |S_exact| = %.2f)' % (n + 1, abs(S - ex[n]).max(), abs(ex[n]).max()))
g = np.loadtxt('data/log.dat')[-1, -10:]
gex = np.array([5, -5, 5, -5, 0.5, 0.5, 0.5, 0.5, 0.2, 0.2])
print('wall gradients:', ' '.join('%.6f' % x for x in g))
print('max |error| of the wall gradients = %.2e' % abs(g - gex).max())
