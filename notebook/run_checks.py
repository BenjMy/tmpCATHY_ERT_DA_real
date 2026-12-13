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

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', 'da_diagnostics'))   # standalone package, no install needed
from da_diagnostics.checks import THRESH, SKIP_VARS, _row, check_dataset   # noqa: E402  (generic checks live in da_diagnostics)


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
