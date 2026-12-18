"""Where does the analysis move the state? Two tables by distance from the ERT electrode block (CATHY frame).

  1. mean |change of the ensemble-mean pressure head| and spread ratio (after / before) at the analysis cycles
  2. RMS of log10(rho_filter_mean / rho_truth) (Archie of the truth; ~0.02 = the 5 % data noise)

Per-layer-constant ic prior: the change does not decay with distance and the resistivity error grows far from the block.

  python diag_update_locality.py <run_dir>/<run>_states.nc [more .nc] [--case NC] [--root ..]
"""
import argparse
import os
import pickle

import numpy as np
import xarray as xr

import plots_synthetic_helpers as H

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('states', nargs='+', help='<run>_states.nc of the runs to compare')
ap.add_argument('--case', default='NC')
ap.add_argument('--root', default='..', help='repo root (data/3d/synthetic/<case>/truth_<case>.pkl)')
ap.add_argument('--box', nargs=6, type=float, default=[1.9, 1.9, -1.2, 3.1, 3.1, 0.1], help='x0 y0 z0 x1 y1 z1 of the electrode block [m]')
ap.add_argument('--max-analyses', type=int, default=5)
a = ap.parse_args()

t = pickle.load(open(os.path.join(a.root, 'data', '3d', 'synthetic', a.case, f'truth_{a.case}.pkl'), 'rb'))
n, phi = np.asarray(t['nodes']), np.asarray(t['porosity_nodes'])
lo, hi = np.array(a.box[:3]), np.array(a.box[3:])
dist = np.linalg.norm(np.maximum(np.maximum(lo - n, n - hi), 0), axis=1)
ar = t['archie_truth']
rfl = t.get('rFluid', 1 / (588 * 1e-4))
rho = lambda sw: rfl * ar['a'] * phi ** (-ar['m']) * np.clip(sw, 1e-3, 1) ** (-ar['n'])
BINS = [('inside', None, 0.01), ('0-0.5 m', 0.01, 0.5), ('0.5-1 m', 0.5, 1.0), ('1-2 m', 1.0, 2.0), ('>2 m', 2.0, 99)]
masks = {k: (dist <= hi_) if lo_ is None else (dist > lo_) & (dist <= hi_) for k, lo_, hi_ in BINS}

for f in a.states:
    ds = xr.open_dataset(f)
    cyc, ia = ds.cycle.values, np.flatnonzero(ds.is_analysis.values)[:a.max_analyses]
    y = H.truth_on_times(t['sw'], t['sw_time'], H.cycles_to_seconds(cyc, t['atm_times']))
    print(f"\n{os.path.basename(f)} | analysis cycles {cyc[ia].tolist()} | block {a.box}")
    print(f"  {'distance':8s} {'nodes':>5s} | mean|d psi| (m) | spread after/before | rms log10 rho err per analysis")
    for k, m in masks.items():
        dm = np.mean([np.abs(ds.analysis.isel(cycle=i).values.mean(0) - ds.psi.isel(cycle=i).values.mean(0))[m].mean() for i in ia])
        sr = np.mean([ds.analysis.isel(cycle=i).values.std(0)[m].mean() / ds.psi.isel(cycle=i).values.std(0)[m].mean() for i in ia])
        er = [np.sqrt(np.mean(np.log10(rho(ds.sw.isel(cycle=i).values.mean(0))[m] / rho(y[i])[m]) ** 2)) for i in ia]
        print(f"  {k:8s} {int(m.sum()):5d} | {dm:15.3f} | {sr:19.2f} | " + ' '.join(f'{x:.3f}' for x in er))
