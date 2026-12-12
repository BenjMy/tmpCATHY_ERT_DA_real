"""NC vs HC: how strong is the time-lapse ERT signal and the TDR signal in the synthetic truth data?
Usage: python signal_nc_vs_hc.py [--root ..] [--noise 0.05]
Per survey: log(rhoa_t/rhoa_0) over quadrupoles present in both; reports median |change|, 95th pct and the
fraction of data whose change exceeds 2*sqrt(2)*noise (detectable above the 5 % noise in one pair of surveys)."""
import argparse, glob, os, numpy as np, pandas as pd

def read_tldat(f):
    rows, go = [], False
    for ln in open(f):
        if ln.startswith('# a b m n'): go = True; continue
        if go and ln.strip():
            p = ln.split()
            if len(p) < 11: continue
            rows.append((int(p[0]), int(p[1]), int(p[2]), int(p[3]), float(p[10])))
    d = pd.DataFrame(rows, columns=['a', 'b', 'm', 'n', 'rhoa'])
    return d[d.rhoa > 0].set_index(['a', 'b', 'm', 'n'])['rhoa']

ap = argparse.ArgumentParser(); ap.add_argument('--root', default='..'); ap.add_argument('--noise', type=float, default=0.05)
a = ap.parse_args(); thr = 2 * np.sqrt(2) * a.noise
for case in ('NC', 'HC'):
    base = os.path.join(a.root, 'data/3d/synthetic', case)
    fs = sorted(glob.glob(os.path.join(base, 'procdata', 'st*t*.tldat')))
    r0 = read_tldat(fs[0]); print(f'\n== {case}: {len(fs)} surveys, {len(r0)} quadrupoles at t0')
    print(' survey  n_common  median|dlog|  p95|dlog|  frac>%.2f' % thr)
    for i, f in enumerate(fs[1:11], 1):
        r = read_tldat(f); c = r0.index.intersection(r.index)
        d = np.abs(np.log(r[c].values / r0[c].values))
        print(f' {i:6d} {len(c):9d} {np.median(d):12.3f} {np.percentile(d, 95):10.3f} {np.mean(d > thr):10.3f}')
    t = pd.read_csv(os.path.join(base, f'tdr_synth_{case}.csv'))
    for z in (15, 30, 50):
        th = t[f'theta_true_{z}']; print(f' TDR {z} cm: theta range {th.min():.3f}-{th.max():.3f} (change {th.max()-th.min():.3f})')
