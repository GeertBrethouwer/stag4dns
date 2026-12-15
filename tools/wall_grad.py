#!/usr/bin/env python3
"""Mean scalar gradients at the two walls from stats.dat (stag4dns or HiCHAN format).

    wall_grad.py [stats.dat] [--order P] [--all] [--log log.dat --tstart T]

For every scalar S<n> in stats.dat: dS/dy at the bottom wall (y = -1) and the top wall (y = +1), their mean
(dS/dy_b + dS/dy_t)/2 and the mean of their magnitudes (|dS/dy_b| + |dS/dy_t|)/2.

dS/dy at a wall is the derivative of the polynomial through the wall value and the P nearest points of the
profile (one-sided finite difference of order P on the stretched grid, weights by Fornberg's algorithm);
default P = 4. --all also prints the orders 2 to 7, which shows how well the result has converged.

Accuracy: stag4dns accumulates the statistics at the cell centres and writes them at the cell faces (the
y-points of stats.dat), interpolated with 4-point weights; the wall value of a Dirichlet scalar is exact, that
of a Neumann scalar is extrapolated (its gradient is prescribed anyway). The interpolation limits the attainable
accuracy to about 4th order: orders above 4-5 do not improve the result and amplify the statistical noise of the
profile. --log averages the wall gradients that stag4dns writes in log.dat (computed with the code's own
operator on the instantaneous mean profiles) over t >= T (trapezoidal rule in time), as an independent check.
"""
import argparse
import sys

import numpy as np


def fornberg(x0, x, m=1):
    """Weights c[j] such that sum c[j] f(x[j]) ~ d^m f/dx^m at x0 (Fornberg 1988)."""
    n = len(x)
    c = np.zeros((n, m + 1))
    c1, c4 = 1.0, x[0] - x0
    c[0, 0] = 1.0
    for i in range(1, n):
        mn = min(i, m)
        c2, c5, c4 = 1.0, c4, x[i] - x0
        for j in range(i):
            c3 = x[i] - x[j]
            c2 *= c3
            if j == i - 1:
                for k in range(mn, 0, -1):
                    c[i, k] = c1 * (k * c[i - 1, k - 1] - c5 * c[i - 1, k]) / c2
                c[i, 0] = -c1 * c5 * c[i - 1, 0] / c2
            for k in range(mn, 0, -1):
                c[j, k] = (c4 * c[j, k] - k * c[j, k - 1]) / c3
            c[j, 0] = c4 * c[j, 0] / c3
        c1 = c2
    return c[:, m]


def wall_gradients(y, s, order):
    """dS/dy at y[0] and y[-1] from the wall value and the `order` nearest points."""
    nb = order + 1
    gb = fornberg(y[0], y[:nb]) @ s[:nb]
    gt = fornberg(y[-1], y[-nb:]) @ s[-nb:]
    return gb, gt


def read_stats(fname):
    """Columns of stats.dat by name (header line '#  y  U V ...'); else HiCHAN's fixed layout."""
    names = None
    with open(fname) as f:
        for line in f:
            if not line.startswith('#'):
                break
            w = line[1:].split()
            if w and w[0] == 'y':
                names = w
    d = np.loadtxt(fname, comments='#', ndmin=2)
    if names is None or len(names) != d.shape[1]:
        # y, 11 flow columns (U V W uu vv ww uv uw vw P pp), then S ss us vs ws per scalar
        ns = (d.shape[1] - 12) // 5
        names = ['y', 'U', 'V', 'W', 'uu', 'vv', 'ww', 'uv', 'uw', 'vw', 'P', 'pp']
        for n in range(1, ns + 1):
            names += ['S%d' % n, 's%ds%d' % (n, n), 'us%d' % n, 'vs%d' % n, 'ws%d' % n]
    return {nm: d[:, i] for i, nm in enumerate(names)}


def log_average(fname, tstart):
    """Time average of the dS<n>dy_b, dS<n>dy_t columns of log.dat over t >= tstart."""
    names = None
    with open(fname) as f:
        for line in f:
            if line.startswith('#') and 'step' in line:
                names = line[1:].split()
    if names is None:
        sys.exit('no header line in ' + fname)
    d = np.loadtxt(fname, comments='#', ndmin=2)
    t = d[:, names.index('time')]
    keep = t >= tstart
    # a restart appends to log.dat: keep the last occurrence of each time
    _, last = np.unique(t[keep][::-1], return_index=True)
    rows = np.sort(np.flatnonzero(keep)[::-1][last])
    t = t[rows]
    if len(t) < 2:
        sys.exit('fewer than two log.dat lines with t >= %g' % tstart)
    trapz = getattr(np, 'trapezoid', None) or np.trapz   # NumPy 2 renamed trapz
    out = {}
    for i, nm in enumerate(names):
        if nm.startswith('dS') and nm[-2:] in ('_b', '_t'):
            out[nm] = trapz(d[rows, i], t) / (t[-1] - t[0])
    return out, t[0], t[-1], len(t)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('stats', nargs='?', default='data/stats.dat')
    ap.add_argument('--order', type=int, default=4, help='order of the one-sided differences (default 4)')
    ap.add_argument('--all', action='store_true', help='also print the orders 2 to 7')
    ap.add_argument('--log', help='log.dat: also average its wall gradients over t >= --tstart')
    ap.add_argument('--tstart', type=float, default=0.0, help='start of the log.dat average')
    a = ap.parse_args()

    c = read_stats(a.stats)
    y = c['y']
    if abs(y[0] + 1) > 1e-8 or abs(y[-1] - 1) > 1e-8:
        sys.exit('stats.dat must start at y = -1 and end at y = +1 (the walls)')
    scal = [nm for nm in c if nm[:1] == 'S' and nm[1:].isdigit()]
    if not scal:
        sys.exit('no scalar columns (S1, S2, ...) in ' + a.stats)
    with open(a.stats) as f:
        first = f.readline().strip()
    print(a.stats + ':', first.lstrip('# '))
    print('%d points in y; one-sided differences of order %d (wall value + %d points)'
          % (len(y), a.order, a.order))
    print('%-6s %15s %15s %15s %15s' % ('scalar', 'dS/dy bottom', 'dS/dy top', 'mean', 'mean |dS/dy|'))
    for nm in scal:
        gb, gt = wall_gradients(y, c[nm], a.order)
        print('%-6s %15.7e %15.7e %15.7e %15.7e' % (nm, gb, gt, 0.5 * (gb + gt), 0.5 * (abs(gb) + abs(gt))))
    if a.all:
        print('\nconvergence with the order (bottom / top):')
        for nm in scal:
            for p in range(2, 8):
                gb, gt = wall_gradients(y, c[nm], p)
                print('%-6s order %d: %15.7e %15.7e' % (nm, p, gb, gt))
    if a.log:
        g, t0, t1, n = log_average(a.log, a.tstart)
        print('\n%s: time average over t = %g ... %g (%d lines), code operator:' % (a.log, t0, t1, n))
        for nm in scal:
            k = nm[1:]
            gb, gt = g.get('dS%sdy_b' % k), g.get('dS%sdy_t' % k)
            if gb is None or gt is None:
                continue
            print('%-6s %15.7e %15.7e %15.7e %15.7e' % (nm, gb, gt, 0.5 * (gb + gt), 0.5 * (abs(gb) + abs(gt))))


if __name__ == '__main__':
    main()
