"""Is the real ERT data inside the prior (and posterior) ensemble? Per survey, from <run>_prior_check.npz.

Written by da_ert_esmda_real.py at the end of every run (any run: the first forward is always the prior). Cheapest
prior-only run: REAL_WITH_DA=0 REAL_NITER=1 (two ensemble forwards, no update).

    python prior_check_real.py <run folder or npz> [--which prior|post] [--out DIR]

Per survey (data as the filter sees them, log10(rhoa)):
  coverage90  share of data inside the ensemble 5-95 % band (well-spread prior: >= ~0.7 with the data error)
  bias        median(obs - ensemble mean)               (systematic offset: Archie a / temperature / geometry)
  ni_mean/sd  normalised innovation (obs - mean) / sqrt(ens var + sigma^2): mean ~0, sd ~1 when the spread is right
  chi2        mean over members of r^T R^-1 r / n       (as ESMDAResult.misfit_history)
Rank histogram of the data in the ensemble (all surveys): U = right spread, flat edges high = too narrow, one side
high = bias. FLAGS: coverage < 0.5, |bias| > 1 sigma of the data, ni_sd > 2.
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd


def load(path):
    if os.path.isdir(path):
        hits = glob.glob(os.path.join(path, '*_prior_check.npz'))
        if not hits:
            raise FileNotFoundError(f"no *_prior_check.npz in {path}")
        path = hits[0]
    return path, dict(np.load(path, allow_pickle=False))


def survey_table(obs, sd, survey, pred, valid=None):
    pred = np.asarray(pred, float)
    if valid is not None:
        pred = pred[:, np.asarray(valid, bool)]
    pred = pred[:, np.isfinite(pred).all(axis=0)] if np.isfinite(pred).all(axis=0).any() else pred
    mean, var = np.nanmean(pred, axis=1), np.nanvar(pred, axis=1, ddof=1)
    lo, hi = np.nanpercentile(pred, 5, axis=1), np.nanpercentile(pred, 95, axis=1)
    ni = (obs - mean) / np.sqrt(var + sd ** 2)
    rank = (pred < obs[:, None]).sum(axis=1)
    chi = ((obs[:, None] - pred) / sd[:, None]) ** 2
    rows = []
    for s in np.unique(survey):
        m = survey == s
        rows.append(dict(survey=int(s), n=int(m.sum()), coverage90=float(np.mean((obs[m] >= lo[m]) & (obs[m] <= hi[m]))),
                         bias=float(np.median(obs[m] - mean[m])), sd_data=float(np.median(sd[m])),
                         spread=float(np.median(np.sqrt(var[m]))), ni_mean=float(np.mean(ni[m])),
                         ni_sd=float(np.std(ni[m])), chi2=float(np.nanmean(chi[m]))))
    t = pd.DataFrame(rows)
    t['flag'] = [', '.join(f for f, c in (('coverage<0.5', r.coverage90 < 0.5), ('bias>1sd', abs(r.bias) > r.sd_data),
                                         ('ni_sd>2', r.ni_sd > 2)) if c) for r in t.itertuples()]
    return t, rank, pred.shape[1]


def plot(tables, ranks, nens, out_png, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    col = {'prior': '#257de0', 'post': '#f47230'}
    fig, ax = plt.subplots(2, 2, figsize=(11, 7))
    for k, t in tables.items():
        ax[0, 0].plot(t.survey, t.coverage90, 'o-', color=col[k], lw=2, ms=8, label=k)
        ax[0, 1].plot(t.survey, t.bias, 'o-', color=col[k], lw=2, ms=8, label=k)
        ax[1, 0].plot(t.survey, t.ni_sd, 'o-', color=col[k], lw=2, ms=8, label=k)
        ax[1, 1].hist(ranks[k], bins=np.arange(nens[k] + 2) - 0.5, color=col[k], alpha=0.6, label=k)
    ax[0, 0].axhline(0.9, color='#999', ls=':'); ax[0, 0].set_ylim(0, 1.02)
    ax[0, 0].set_title('share of data in the 5-95 % ensemble band', loc='left', fontsize=10)
    ax[0, 1].axhline(0, color='#999', ls=':')
    ax[0, 1].set_title('median(obs - ensemble mean) [log10 rhoa]', loc='left', fontsize=10)
    ax[1, 0].axhline(1, color='#999', ls=':')
    ax[1, 0].set_title('sd of the normalised innovation (1 = spread right)', loc='left', fontsize=10)
    ax[1, 1].set_title('rank of the data in the ensemble', loc='left', fontsize=10)
    for a in ax.flat:
        a.grid(alpha=.25); a.legend(frameon=False, fontsize=9)
        for sp in ('top', 'right'):
            a.spines[sp].set_visible(False)
    for a in (ax[0, 0], ax[0, 1], ax[1, 0]):
        a.set_xlabel('survey')
    fig.suptitle(title, x=0.01, ha='left', fontsize=12)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    return out_png


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run')
    ap.add_argument('--which', choices=['prior', 'post', 'both'], default='both')
    ap.add_argument('--out', default=None)
    a = ap.parse_args(argv)
    path, d = load(a.run)
    out = a.out or os.path.dirname(path)
    base = os.path.join(out, os.path.basename(path).replace('_prior_check.npz', ''))
    which = ['prior', 'post'] if a.which == 'both' else [a.which]
    if a.which == 'both' and not bool(d.get('with_da', True)):
        which = ['prior']                                       # open loop: posterior = prior
    tables, ranks, nens = {}, {}, {}
    for k in which:
        t, r, n = survey_table(d['obs'], d['sd'], d['survey'], d[f'pred_{k}'], d.get('valid'))
        tables[k], ranks[k], nens[k] = t, r, n
        t.to_csv(f"{base}_{k}_check.csv", index=False)
        print(f"\n{k} ({n} members):\n" + t.round(3).to_string(index=False))
    hold = json.loads(str(d.get('holdout', '{}')) or '{}')
    if hold:
        print("\nheld-out surveys (posterior reduced chi-square):", dict(zip(hold['times'], np.round(hold['misfit'], 2))))
    png = plot(tables, ranks, nens, f"{base}_prior_check.png",
               f"{str(d.get('case', ''))} {str(d.get('scenario', ''))}: data inside the ensemble?")
    print("\nfigure:", png)
    return tables


if __name__ == '__main__':
    main()
