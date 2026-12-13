"""Linear identifiability of the Ks groups from the PRIOR ensemble of an ES-MDA run (no new simulation).

Uses `<run>_params.nc` written by `da_ert_synthetic.py --da-type esmda`:
    Ks0, Ks1, ...    (iteration, member)   iteration 0 = prior draws
    prediction       (run, obs, member)    run 0 = forward model of the prior ensemble (log10 rhoa if the run assimilated log data)
    valid            (member)

For every member the prior draw of log10(Ks) is regressed against the predicted data (ordinary least squares, N members, p groups):
    y_i(m) = y_i0 + sum_k J_ik * (log10 Ks_k(m) - mean_k) + residual_i(m)
J = sensitivity of data i to log10 Ks_k. The data noise is the ERT relative error (log10 units: 0.4343 * err/100).
Gauss-Newton (linear) posterior with prior covariance C0 = cov(log10 Ks) of the ensemble:
    C_post = (C0^-1 + J^T R^-1 J)^-1.
(J is cross-fitted on two halves of the members to avoid a noise bias.)
posterior sd / prior sd close to 1 -> the data do not constrain that parameter; << 1 -> constrained.

Two noise levels are reported: 'noise only' (optimistic: data independent, perfect model) and 'noise + nuisance' (the regression
residual, i.e. the part of the prediction spread NOT explained by Ks (ic draw, other parameters, non-linearity) is added to the noise).

Usage:  python identifiability_from_esmda.py <run>_params.nc [--obs-err 10] [--inflate 1]
"""
import argparse

import numpy as np
import xarray as xr

LOG10E = 0.4342944819


import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', 'da_diagnostics'))   # standalone package, no install needed
from da_diagnostics.identifiability import analyse, plot_identifiability   # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('params_nc')
    ap.add_argument('--obs-err', type=float, default=10.0, help='relative ERT error [%%] assumed in that run (default 10)')
    ap.add_argument('--inflate', type=float, default=1.0, help='extra factor on the noise sd (e.g. 1.6 for chi2 = 2.6)')
    ap.add_argument('--linear-data', action='store_true', help='predictions are rhoa (not log10 rhoa): noise sd = err * |value|')
    ap.add_argument('--plot', default=None, help='png of the figure (default: <params_nc without .nc>_identifiability.png); --no-plot to skip')
    ap.add_argument('--no-plot', action='store_true')
    a = ap.parse_args()
    d = xr.open_dataset(a.params_nc)
    names = [v for v in d.data_vars if d[v].dims == ('iteration', 'member') and not v.startswith('ic')]   # Ks*, VGP, Archie ...
    ks0 = np.stack([d[k].values[0] for k in names], axis=1)       # (member, p) prior draws
    pred = d['prediction'].values[0]                              # (obs, member) prior forward run
    ok = np.isfinite(pred).all(0) & np.isfinite(ks0).all(1)
    print(f'members with a finite prior prediction: {ok.sum()} / {ok.size}')
    pred = pred[:, ok]
    ks0 = ks0[ok]
    if a.linear_data:
        sigma = a.obs_err / 100.0 * np.abs(pred.mean(1))
    else:
        sigma = LOG10E * a.obs_err / 100.0
    out = analyse(ks0, pred, sigma, names=names, inflate=a.inflate)
    if not a.no_plot:
        f = a.plot or a.params_nc.replace('.nc', '') + f'_identifiability_oe{a.obs_err:g}_inf{a.inflate:g}.png'
        print('figure:', plot_identifiability(out, f, title=f'{a.params_nc.split("/")[-1]} | obs-err {a.obs_err:g} % x {a.inflate:g}'))


if __name__ == '__main__':
    main()
