"""Health check of ONE finished ES-MDA run (PASS / WARN / FAIL), from the files the run already wrote.

    python run_checks.py ../simulations/<run>/<run>_params.nc [--truth Ks0=2.1e-6,Ks1=2.3e-6] [--obs-err-is-true 1]
    python run_checks.py <run name or any part of it>            # looked up in ../simulations
Writes <params>_checks.json next to the file; exit code 1 if a check FAILs.

Each check exists because a real problem of this study went unnoticed without it:
  valid_members      CATHY stalls, bounds reflecting          (members dropped for good at each iteration)
  members_differ     prior members identical                   (no spread: the perturbation never reached the model)
  update_reaches     predictions IDENTICAL at every iteration  although the parameters changed
                     (= the soil file was never rewritten: the HC soil-write bug, misfit stuck at 1.208)
  soil_files         the member soil files are byte-identical  (same bug, from the files)
  misfit_level       final reduced chi-square far from 1       (an unestimable error source: ic field -> ~16 % floor)
  misfit_trend       misfit flat or rising over the iterations
  collapse           posterior sd / prior sd << 1              (the sd is then NOT an uncertainty)
  members_vs_params  members < 3 x parameters                  (regressions / identifiability saturated, meaningless)
  truth_distance     truth (if given) many posterior sd away   (overconfident posterior)
Thresholds are the module constants below: set them from your own runs (they are not a standard).
"""
import argparse
import glob
import hashlib
import json
import os
import sys

import numpy as np

THRESH = dict(valid_warn=0.9, valid_fail=0.5,
              misfit_warn=1.5, misfit_fail=3.0, misfit_rise=1.10,
              collapse_warn=0.05, members_per_param=3.0, truth_sd_warn=3.0, truth_sd_fail=6.0)
SKIP_VARS = ('prediction', 'misfit', 'alpha', 'valid')


def _row(name, status, detail):
    return dict(check=name, status=status, detail=detail)


def check_dataset(ds, truth=None, soil_hashes=None, th=THRESH):
    """Pure function: list of dict(check, status, detail) from an xarray.Dataset written by pyCATHY ES-MDA."""
    out = []
    names = [v for v in ds.data_vars if v not in SKIP_VARS and ds[v].dims[:2] == ('iteration', 'member')]
    valid = np.asarray(ds['valid'].values, bool) if 'valid' in ds else np.ones(ds.sizes['member'], bool)
    n_valid, n_all = int(valid.sum()), int(valid.size)
    frac = n_valid / max(n_all, 1)
    out.append(_row('valid_members', 'FAIL' if frac < th['valid_fail'] else 'WARN' if frac < th['valid_warn'] else 'PASS',
                    f'{n_valid}/{n_all} members kept'))

    pred = np.asarray(ds['prediction'].values, float) if 'prediction' in ds else None   # (run, obs, member)
    moved = 0.0                                          # largest relative change of a parameter between prior and posterior
    for n in names:
        a = np.asarray(ds[n].values, float)[:, valid]
        moved = max(moved, float(np.nanmax(np.abs(a[-1] - a[0]) / (np.abs(a[0]) + 1e-300))))
    if pred is not None:
        p0 = pred[0][:, valid] if valid.any() else pred[0]
        spread0 = float(np.nanmean(np.nanstd(p0, axis=1)))
        out.append(_row('members_differ', 'FAIL' if spread0 == 0 else 'PASS', f'prior prediction sd across members {spread0:.3g}'))
        if pred.shape[0] > 1:
            dif = max(float(np.nanmean(np.abs(np.nanmean(pred[k], 1) - np.nanmean(pred[0], 1)))) for k in range(1, pred.shape[0]))
            if dif == 0 and moved > 0:
                out.append(_row('update_reaches', 'FAIL', 'predictions are IDENTICAL at every iteration although the parameters '
                                f'changed (max relative change {moved:.2g}): the updates do not reach the model'))
            else:
                out.append(_row('update_reaches', 'PASS', f'ensemble-mean prediction changes by {dif:.3g}'))

    if 'misfit' in ds:
        m = np.asarray(ds['misfit'].values, float)
        fin = float(m[-1])
        out.append(_row('misfit_level', 'FAIL' if fin > th['misfit_fail'] else 'WARN' if fin > th['misfit_warn'] else 'PASS',
                        f'misfit {np.array2string(m, precision=3)} (reduced chi-square; meaningful when --obs-err = the true noise)'))
        flat = len(m) > 2 and float(np.ptp(m[1:])) < 1e-6 and moved > 0
        rise = len(m) > 2 and m[-1] > th['misfit_rise'] * np.nanmin(m[1:-1])
        out.append(_row('misfit_trend', 'FAIL' if flat else 'WARN' if rise else 'PASS',
                        'flat while the parameters change' if flat else 'last pass worse than the best iteration' if rise
                        else 'decreasing / converged'))

    ratios = {}
    for n in names:
        a = np.asarray(ds[n].values, float)[:, valid]
        s0, s1 = float(np.nanstd(a[0])), float(np.nanstd(a[-1]))
        ratios[n] = s1 / s0 if s0 > 0 else np.nan
    if ratios:
        worst = min(ratios, key=lambda k: ratios[k])
        bad = [k for k, v in ratios.items() if v < th['collapse_warn']]
        out.append(_row('collapse', 'WARN' if bad else 'PASS',
                        f'sd/prior: ' + ', '.join(f'{k} {v:.2f}' for k, v in ratios.items())
                        + (f' -> {bad} collapsed: the posterior sd is not an uncertainty' if bad else '')))
        need = th['members_per_param'] * len(names)
        out.append(_row('members_vs_params', 'WARN' if n_valid < need else 'PASS',
                        f'{n_valid} members for {len(names)} parameters (>= {need:g} wanted for regression / identifiability)'))

    if truth:
        rows, status = [], 'PASS'
        for n, t in truth.items():
            if n not in names:
                continue
            a = np.asarray(ds[n].values, float)[-1][valid]
            sd = float(np.nanstd(a))
            z = (float(np.nanmedian(a)) - t) / sd if sd > 0 else np.inf
            rows.append(f'{n} x{np.nanmedian(a) / t:.2f} ({z:+.1f} sd)')
            if abs(z) > th['truth_sd_fail']:
                status = 'WARN' if status == 'PASS' else status      # information, not a failure of the run
            elif abs(z) > th['truth_sd_warn'] and status == 'PASS':
                status = 'WARN'
        out.append(_row('truth_distance', status, '; '.join(rows)))

    if soil_hashes is not None:
        if len(soil_hashes) < 2:
            out.append(_row('soil_files', 'WARN', 'fewer than 2 member soil files found'))
        else:
            same = len(set(soil_hashes)) == 1
            out.append(_row('soil_files', 'FAIL' if same else 'PASS',
                            'all member soil files are byte-identical: the perturbation / updates never reached them' if same
                            else f'{len(set(soil_hashes))} different soil files among {len(soil_hashes)} members'))
    return out


def soil_hashes_of(params_nc, max_members=8):
    base = os.path.dirname(os.path.abspath(params_nc))
    files = sorted(glob.glob(os.path.join(base, 'DA_Ensemble', 'cathy_*', 'input', 'soil')))[:max_members]
    if not files:
        return None
    return [hashlib.md5(open(f, 'rb').read()).hexdigest() for f in files]


def find_params(arg, sim_dir='../simulations'):
    if os.path.isfile(arg):
        return arg
    hits = sorted(glob.glob(os.path.join(sim_dir, '**', f'*{arg}*_params.nc'), recursive=True))
    if not hits:
        raise SystemExit(f'no *_params.nc matching {arg!r} in {sim_dir}')
    return hits[0]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('run', help='params.nc path, or part of a run name')
    ap.add_argument('--truth', default='', help='optional, e.g. Ks0=2.1e-6,Ks1=2.3e-6 (physical units)')
    ap.add_argument('--sim-dir', default='../simulations')
    a = ap.parse_args(argv)
    import xarray as xr
    path = find_params(a.run, a.sim_dir)
    truth = {k: float(v) for k, v in (p.split('=') for p in a.truth.split(',') if p)} if a.truth else None
    rows = check_dataset(xr.open_dataset(path), truth=truth, soil_hashes=soil_hashes_of(path))
    print(path)
    for r in rows:
        print(f"  [{r['status']:4s}] {r['check']:18s} {r['detail']}")
    summ = 'FAIL' if any(r['status'] == 'FAIL' for r in rows) else 'WARN' if any(r['status'] == 'WARN' for r in rows) else 'PASS'
    print(f'  => {summ}')
    out = path.replace('_params.nc', '_checks.json')
    json.dump(dict(params=os.path.basename(path), summary=summ, checks=rows, thresholds=THRESH), open(out, 'w'), indent=1)
    return 1 if summ == 'FAIL' else 0


if __name__ == '__main__':
    sys.exit(main())
