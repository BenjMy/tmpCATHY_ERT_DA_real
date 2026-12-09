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


def analyse(ks_prior, pred, sigma, names=None, inflate=1.0, verbose=True, n_null=5, _null=False):
    """ks_prior: (N, p) physical Ks; pred: (nobs, N); sigma: float or (nobs,) in the units of pred. Returns dict."""
    ks_prior = np.asarray(ks_prior, float)
    pred = np.asarray(pred, float)
    n, p = ks_prior.shape
    names = names or [f'Ks{k}' for k in range(p)]
    x = np.log10(ks_prior)
    xc = x - x.mean(0)
    yc = pred - pred.mean(1, keepdims=True)                      # (nobs, N)
    beta, *_ = np.linalg.lstsq(xc, yc.T, rcond=None)             # (p, nobs)
    J = beta.T                                                   # (nobs, p)
    perm = np.random.default_rng(0).permutation(n)
    h1, h2 = perm[: n // 2], perm[n // 2:]

    def _half(idx):
        xh = x[idx] - x[idx].mean(0)
        yh = pred[:, idx] - pred[:, idx].mean(1, keepdims=True)
        return np.linalg.lstsq(xh, yh.T, rcond=None)[0].T
    J1, J2 = _half(h1), _half(h2)
    res = yc - J @ xc.T
    dof = max(n - p - 1, 1)
    res_var = (res ** 2).sum(1) / dof                            # (nobs,)
    r2 = 1.0 - (res ** 2).sum(1) / np.maximum((yc ** 2).sum(1), 1e-300)
    sd0 = xc.std(0, ddof=1)
    C0 = np.cov(xc.T).reshape(p, p)
    out = dict(names=names, sd_prior=sd0, J=J, r2_median=float(np.median(r2)))
    sig2 = (np.asarray(sigma, float) * inflate) ** 2 * np.ones(pred.shape[0])
    for label, var in (('noise only', sig2), ('noise + nuisance', sig2 + res_var)):
        # J is estimated from N members: its sampling noise would add a positive bias to J^T R^-1 J (large with ~40000 data and few
        # members). Cross-fit: J1, J2 from two independent halves of the members, info = J1^T R^-1 J2 (their noises are independent).
        info = 0.5 * ((J1 / var[:, None]).T @ J2 + (J2 / var[:, None]).T @ J1)
        w, v = np.linalg.eigh(0.5 * (info + info.T))
        info = (v * np.clip(w, 0.0, None)) @ v.T + 1e-12 * np.eye(p)      # keep it positive semi-definite
        Cpost = np.linalg.inv(np.linalg.inv(C0) + info)
        sdp = np.sqrt(np.diag(Cpost))
        corr = Cpost / np.outer(sdp, sdp)
        snr = np.abs(J) * sd0[None, :] / np.sqrt(var)[:, None]   # (nobs, p): data change for a 1-sd prior change / noise
        out[label] = dict(ratio=sdp / sd0, corr=corr, snr_median=np.median(snr, 0), frac_snr_gt1=(snr > 1).mean(0),
                          n_eff=(snr ** 2).sum(0))
    out['res_sd_median'] = float(np.sqrt(np.median(res_var)))
    if not _null and n_null:
        # null calibration: shuffle the members of the predictions (no real Ks -> data link) and redo the analysis. A parameter is
        # only identified if its post/prior sd is clearly BELOW this null value (the estimate of J from few members is noisy).
        rng = np.random.default_rng(1)
        nulls = [analyse(ks_prior, pred[:, rng.permutation(n)], sigma, names, inflate, False, 0, True) for _ in range(n_null)]
        for label in ('noise only', 'noise + nuisance'):
            out[label]['null_ratio'] = np.median([o[label]['ratio'] for o in nulls], axis=0)
    out['sigma_median'] = float(np.sqrt(np.median(sig2)))
    if verbose:
        print(f'members used: {n} | groups: {p} | data: {pred.shape[0]} | noise sd (median, pred units): {out["sigma_median"]:.4f} '
              f'| residual sd unexplained by Ks (median): {out["res_sd_median"]:.4f} | median R2 of the regression: {out["r2_median"]:.2f}')
        print('prior sd of log10 Ks:', {nm: round(float(s), 3) for nm, s in zip(names, sd0)})
        for label in ('noise only', 'noise + nuisance'):
            o = out[label]
            print(f'\n[{label}]')
            print(f'{"":6s}{"post/prior sd":>15s}{"null (shuffled)":>17s}{"median SNR":>12s}{"% data SNR>1":>14s}')
            for k, nm in enumerate(names):
                nl = o['null_ratio'][k] if 'null_ratio' in o else float('nan')
                print(f'{nm:6s}{o["ratio"][k]:15.2f}{nl:17.2f}{o["snr_median"][k]:12.2f}{100 * o["frac_snr_gt1"][k]:14.1f}')
            if p > 1:
                print('posterior correlation:\n', np.round(o['corr'], 2))
        print('\nreading: a parameter is identified only if post/prior sd is clearly BELOW its null value (shuffled members = no real link);\n         ~null = not identifiable; |corr| > 0.8 = only a combination is identified')
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('params_nc')
    ap.add_argument('--obs-err', type=float, default=10.0, help='relative ERT error [%%] assumed in that run (default 10)')
    ap.add_argument('--inflate', type=float, default=1.0, help='extra factor on the noise sd (e.g. 1.6 for chi2 = 2.6)')
    ap.add_argument('--linear-data', action='store_true', help='predictions are rhoa (not log10 rhoa): noise sd = err * |value|')
    a = ap.parse_args()
    d = xr.open_dataset(a.params_nc)
    names = [v for v in d.data_vars if v.startswith('Ks')]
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
    analyse(ks0, pred, sigma, names=names, inflate=a.inflate)


if __name__ == '__main__':
    main()
