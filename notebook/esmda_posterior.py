"""ES-MDA posterior summary from <run>_params.nc, and the fix of <run>_run.json.

Why: for ES-MDA, pyCATHY writes <run>_run.json 'parameters' from dict_parm_pert, which holds the prior and ONE update
(n_updates = 1). Its final_mean / final_sd are therefore not the posterior of the last ES-MDA iteration (they match no
iteration of params.nc). params.nc holds every iterate; this module recomputes the posterior from its LAST iteration,
valid members only, and rewrites run.json (the old values are kept as *_dict_parm_pert).

    python esmda_posterior.py ../simulations/<run>/<run>_params.nc            # print the table, rewrite <run>_run.json
    python esmda_posterior.py <part of a run name> --dry-run                   # print only
    python esmda_posterior.py --all ../simulations                             # every ES-MDA run of a folder

da_ert_synthetic.py calls fix_run_json() at the end of every ES-MDA run.
"""
import argparse
import glob
import json
import os

import numpy as np

SKIP = {'valid', 'alpha', 'misfit', 'holdout_misfit', 'holdout_time'}


def _iter_member(ds, name):
    v = ds[name]
    arr = np.asarray(v, float)
    dims = [str(d).lower() for d in getattr(v, 'dims', ())]
    if arr.ndim != 2:
        return None
    if any(k in dims[0] for k in ('member', 'ens')):
        arr = arr.T
    return arr                                                   # (iteration, member)


def posterior_summary(ds):
    """{parameter: dict(prior_mean, prior_sd, final_mean, final_sd, contraction, n_iter, n_valid)} from the first and last
    iteration of params.nc, valid members only. sd with ddof=1. Ks: also the sd of log10 (contraction_log10)."""
    ok = None
    if 'valid' in ds:
        ok = np.asarray(ds['valid']).astype(bool).ravel()
    out = {}
    for name in ds.data_vars:
        if name in SKIP:
            continue
        arr = _iter_member(ds, name)
        if arr is None or arr.shape[0] < 2:
            continue
        if ok is not None and ok.size == arr.shape[1] and ok.any():
            arr = arr[:, ok]
        p, f = arr[0], arr[-1]
        r = dict(prior_mean=float(np.nanmean(p)), prior_sd=float(np.nanstd(p, ddof=1)),
                 final_mean=float(np.nanmean(f)), final_sd=float(np.nanstd(f, ddof=1)),
                 n_iter=int(arr.shape[0] - 1), n_valid=int(arr.shape[1]))
        r['contraction'] = 1 - r['final_sd'] / r['prior_sd'] if r['prior_sd'] > 0 else None
        if name.startswith('Ks') and np.all(arr > 0):
            lp, lf = np.log10(p), np.log10(f)
            s0, s1 = float(np.std(lp, ddof=1)), float(np.std(lf, ddof=1))
            r['contraction_log10'] = 1 - s1 / s0 if s0 > 0 else None
        out[str(name)] = r
    return out


def run_json_of(params_nc):
    return params_nc[:-len('_params.nc')] + '_run.json'


def fix_run_json(params_nc, dry_run=False):
    """Rewrite final_mean / final_sd / contraction / n_updates of <run>_run.json from the last iteration of params.nc.
    Returns the summary. Old values kept as final_mean_dict_parm_pert, final_sd_dict_parm_pert. No run.json: summary only."""
    import xarray as xr
    with xr.open_dataset(params_nc) as ds:
        summ = posterior_summary(ds)
    rj = run_json_of(params_nc)
    if dry_run or not os.path.isfile(rj):
        return summ
    with open(rj) as f:
        run = json.load(f)
    pars = run.setdefault('parameters', {})
    for name, s in summ.items():
        v = pars.setdefault(name, {})
        if v.get('final_source') != 'params.nc last iteration':
            v['final_mean_dict_parm_pert'] = v.get('final_mean')
            v['final_sd_dict_parm_pert'] = v.get('final_sd')
        v.update(final_mean=s['final_mean'], final_sd=s['final_sd'], contraction=s['contraction'],
                 n_updates=s['n_iter'], final_source='params.nc last iteration', n_valid=s['n_valid'])
        v.setdefault('prior_sd', s['prior_sd'])
        if 'contraction_log10' in s:
            v['contraction_log10'] = s['contraction_log10']
    tmp = rj + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(run, f, indent=1)
    os.replace(tmp, rj)
    return summ


def _print(path, summ):
    print(path)
    print(f"  {'parameter':<14}{'prior mean':>12}{'prior sd':>11}{'final mean':>12}{'final sd':>11}{'sd/prior':>9}{'iter':>5}")
    for k, s in summ.items():
        ratio = s['final_sd'] / s['prior_sd'] if s['prior_sd'] > 0 else float('nan')
        print(f"  {k:<14}{s['prior_mean']:>12.4g}{s['prior_sd']:>11.3g}{s['final_mean']:>12.4g}{s['final_sd']:>11.3g}"
              f"{ratio:>9.3f}{s['n_iter']:>5}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run', nargs='?', help='params.nc path, or part of a run name (looked up in --sim-dir)')
    ap.add_argument('--sim-dir', default='../simulations')
    ap.add_argument('--all', metavar='DIR', help='every *_params.nc under DIR')
    ap.add_argument('--dry-run', action='store_true', help='print, do not rewrite run.json')
    a = ap.parse_args(argv)
    if a.all:
        paths = sorted(glob.glob(os.path.join(a.all, '**', '*_params.nc'), recursive=True))
    elif a.run and a.run.endswith('_params.nc'):
        paths = [a.run]
    elif a.run:
        paths = sorted(glob.glob(os.path.join(a.sim_dir, '**', f'*{a.run}*_params.nc'), recursive=True))
    else:
        ap.error('give a run or --all DIR')
    if not paths:
        raise SystemExit('no *_params.nc found')
    for p in paths:
        _print(p, fix_run_json(p, dry_run=a.dry_run))
        if not a.dry_run and os.path.isfile(run_json_of(p)):
            print('  ->', run_json_of(p), 'rewritten')


if __name__ == '__main__':
    main()
