"""Set-up check (todo.md 5.3): states of the `--no-da --no-perturb` run versus the truth states.

plots_synthetic.py scores only DA runs (an open-loop run is paired with a DA run), so a lone `..._noDA_..._nopert` run is not scored by it.
This script scores that run alone. With every prior sigma frozen and the nominals = truth, the DA model must reproduce the truth `sw` and
`psi` to solver precision; a larger RMSE means the DA set-up differs from the truth generation (ic, atmospheric forcing, solver, mesh).

    python nopert_check.py SYN_NC_ic_enkf_N2_s42_noDA_unbiased_nopert [--case NC] [--sim-dir ../simulations]
"""
import argparse
import os
import pickle

import numpy as np

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('run')
ap.add_argument('--case', default='NC', choices=['NC', 'HC'])
ap.add_argument('--root', default=None)
ap.add_argument('--sim-dir', default=None)
ap.add_argument('--truth', default=None)
args = ap.parse_args()

import project_paths as PP
P = PP.get()
P.setup_sys_path()
import plots_synthetic_helpers as H

ROOT = args.root or P.root_str
TOML = P.is_root(ROOT)
SIM_DIR = args.sim_dir or (P.simulations if TOML else os.path.join(ROOT, 'simulations'))
tf = args.truth or os.path.join(P.synthetic_case_dir(args.case) if TOML else os.path.join(ROOT, 'data', '3d', 'synthetic', args.case),
                                f'truth_{args.case}.pkl')
with open(tf, 'rb') as f:
    truth = pickle.load(f)
atm_times = np.asarray(truth['atm_times'], float)
xyz = np.asarray(truth['nodes'], float)
nodes = np.arange(len(xyz))
lo, hi = np.array([1.9, 1.9, -1.2]), np.array([3.1, 3.1, 0.1])        # ERT block, CATHY frame (as printed by plots_synthetic.py)
inbox = H.nodes_in_box(xyz, lo, hi)

from pyCATHY.DA.cathy_DA import DA
sim = DA(dirName=SIM_DIR + '/', prj_name=args.run, notebook=True)
res = sim.load_backup(prefer=('.pkl', '.parquet'), df_DA=False)
ds = res['states'] if 'states' in res else None
assert ds is not None, f"no compact states for {args.run} (loaded: {', '.join(res) or 'nothing'})"
print(f'run {args.run}: members {ds.sizes.get("member")} | cycles {ds.sizes.get("cycle")} | nodes stored {ds.sizes.get("node")}')

for field in ('sw', 'psi'):
    cyc, mem, nod, a = H.ensemble_array_ds(ds, field, nodes=nodes)
    t_s = H.cycles_to_seconds(cyc, atm_times)
    y = H.truth_on_times(truth[field], truth['sw_time'], t_s, nodes=nodes)
    m = np.nanmean(a, axis=1)                                      # ensemble mean [t, node]
    err = m - y
    spread = np.nanmean(np.nanstd(a, axis=1, ddof=1), axis=1)
    ok = np.isfinite(err).any(0)
    print(f'\n[{field}] nodes with values: {int(ok.sum())}/{len(nodes)}')
    for label, mask in (('all nodes', ok), ('in ERT block', ok & inbox)):
        if not mask.any():
            continue
        r = np.sqrt(np.nanmean(err[:, mask] ** 2, axis=1))
        print(f'  {label:13s} rmse over cycles: mean {np.nanmean(r):.3e} | max {np.nanmax(r):.3e} | last {r[-1]:.3e} '
              f'| max |err| {np.nanmax(np.abs(err[:, mask])):.3e}')
    print(f'  ensemble spread (members identical -> ~0): max {np.nanmax(spread):.2e}')
    # error in time: non-zero already at cycle 0 -> the INITIAL CONDITION differs; zero first, then growing -> the flow (Ks, VGP, forcing, solver)
    rows = [(i, t_s[i] / 3600.0, np.sqrt(np.nanmean(err[i, ok] ** 2)), np.sqrt(np.nanmean(err[i, ok & inbox] ** 2)) if (ok & inbox).any() else np.nan)
            for i in range(len(t_s))]
    print('  cycle   t [h]   rmse all   rmse ERT block')
    for i, th, ra, rb in rows[:: max(1, len(rows) // 14)] + [rows[-1]]:
        print(f'  {i:5d} {th:7.2f} {ra:10.3e} {rb:12.3e}')
    scale = np.nanstd(y[:, ok])
    print(f'  truth spatial/temporal sd {scale:.3e} -> relative rmse (all nodes, mean over cycles): '
          f'{np.nanmean(np.sqrt(np.nanmean(err[:, ok] ** 2, axis=1))) / scale:.2e}')
print('\nreading: rmse ~1e-6 (sw) / 1e-4 m (psi) or less = the DA model reproduces the truth; clearly larger = the set-up differs.')
