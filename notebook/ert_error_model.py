"""ERT data-error model from normal / reciprocal pairs of the raw Syscal exports (real NC data).

Plan "real-data ES-MDA inversion (NC, ERT)", 2026-12-17. numpy + pandas only (matplotlib only for
``plot_report``), so everything here runs in the cloud tests.

Pipeline (``build_error_model``):
  1. ``read_raw_survey``   raw ``st5tXX.csv`` -> one row per measured quadrupole (A, B, M, N, R, I, V, ...).
                           Electrode numbers = the xA..xN columns (some exports lack the 'N electrode' columns).
  2. ``pair_reciprocals``  one row per normal/reciprocal pair (key = canonical quadrupole, see ``quad_key``):
                           R_n, R_r, relative error e = (R_n - R_r) / |mean|, min current, min |V|, max stacking dev.
  3. ``flag_pairs``        filter chain (zero current, small |V|, sign flip, reciprocal error, stacking, |k|,
                           failing electrodes) -> bool 'ok' per pair and survey, with the reason.
  4. ``fit_error_model``   sigma_R = a + b |R| per survey (68 % envelope of |R_n - R_r| binned in |R|, a >= 0).
  5. ``time_correlation``  Spearman correlation of e between surveys (same quadrupole): the reciprocal error of a
                           quadrupole persists in time (lag-1 ~ 0.7 on NC), so ES-MDA, which stacks every survey in
                           one data vector, overweights the data with a diagonal R. ``time_inflation`` turns the
                           correlation into a variance factor per survey (row sum of the correlation matrix).
  6. ``ErrorModel.row_error_pct``  relative error [%] per row of a (filtered) .tldat file:
                           sqrt(sigma_meas^2 + sigma_model^2) / |R| x sqrt(inflation). pyCATHY make_data_cov takes one
                           value per datum (data_err_unit 'percent'); read_observations must then get obs_cov_type=None
                           (its 'data_err' helper tiles data_err n times: n^2 values for a per-row array).
                           ``survey_error_pct``: one equivalent % per survey (RMS over the kept pairs), for the report
                           and the per-survey mode.

Quadrupoles in the processed .tldat files are matched to the pairs with ``quad_key`` (orientation free), so the
kept keys of a survey can be passed to ``ert_data.filter_tldat(keep_keys=...)``.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

ELEC_COLS = ('xA (m)', 'xB (m)', 'xM (m)', 'xN (m)')


# --------------------------------------------------------------------------------------------------
# 1-2. reading and pairing
# --------------------------------------------------------------------------------------------------
def quad_key(a, b, m, n):
    """Orientation-free key of a quadrupole: the same for (A,B,M,N), its reciprocal (M,N,A,B) and the
    electrode swaps inside a dipole (which only flip the sign of R)."""
    d1, d2 = tuple(sorted((int(a), int(b)))), tuple(sorted((int(m), int(n))))
    return min(d1, d2) + max(d1, d2)


def halfspace_k(elecs, A, B, M, N):
    """Geometric factor [m] of a homogeneous half-space (surface z = 0) for electrodes at any depth:
    k = 4 pi / (G_AM - G_AN - G_BM + G_BN), G_ij = 1/r_ij + 1/r_ij' (image of j above the surface).
    ``elecs`` (n, 3) positions, A..N 1-based electrode numbers. Same as pygimli
    ``ert.createGeometricFactors(numerical=False)`` (checked on the NC data, rel. diff ~1e-15)."""
    E = np.asarray(elecs, dtype=float)

    def G(i, j):
        pi, pj = E[np.asarray(i) - 1], E[np.asarray(j) - 1].copy()
        r = np.linalg.norm(pi - pj, axis=1)
        pj[:, 2] *= -1
        return 1.0 / r + 1.0 / np.linalg.norm(pi - pj, axis=1)

    with np.errstate(divide='ignore', invalid='ignore'):
        return 4 * np.pi / (G(A, M) - G(A, N) - G(B, M) + G(B, N))


def read_raw_survey(csv_file, elecs=None):
    """Raw Syscal csv export -> DataFrame A, B, M, N (int), R [ohm] (= V/I, NaN at zero current), I [mA],
    V [mV], dev [%] (stacking deviation), k [m] (geometric factor), rho [ohm.m].

    The instrument's 'Coef. k' / 'Rho' assume its own (line) electrode layout and are WRONG for the 3D
    borehole + surface array (sign agreement with the measured R ~66 %): with ``elecs`` (n, 3 positions in
    the electrode numbering) k is the half-space factor of the real layout (``halfspace_k``) and rho = R k;
    without it the instrument values are kept (k_source = 'instrument')."""
    df = pd.read_csv(csv_file, encoding='latin1')
    missing = [c for c in ELEC_COLS + ('VMN (mV)', 'IAB (mA)') if c not in df.columns]
    if missing:
        raise ValueError(f"{csv_file}: missing columns {missing}")
    out = pd.DataFrame({k: pd.to_numeric(df[c], errors='coerce').round().astype(int)
                        for k, c in zip('ABMN', ELEC_COLS)})
    out['I'] = pd.to_numeric(df['IAB (mA)'], errors='coerce')
    out['V'] = pd.to_numeric(df['VMN (mV)'], errors='coerce')
    out['R'] = out['V'] / out['I'].where(out['I'] > 0)
    out['dev'] = pd.to_numeric(df.get('Dev. Rho (%)'), errors='coerce')
    out['k'] = pd.to_numeric(df.get('Coef. k (m)'), errors='coerce')
    out['rho'] = pd.to_numeric(df.get('Rho (Ohm.m)'), errors='coerce')
    out.attrs['k_source'] = 'instrument'
    if elecs is not None:
        out['k'] = halfspace_k(elecs, out.A, out.B, out.M, out.N)
        out['rho'] = out['R'] * out['k']
        out.attrs['k_source'] = 'halfspace'
    return out


def pair_reciprocals(raw):
    """One row per normal/reciprocal pair, indexed by ``quad_key``. The 'normal' is the row whose (A, B)
    sorts before its (M, N). Columns: Rn, Rr (signed, in the orientation of the normal), Ravg, e (signed
    relative error (Rn - Rr) / |Ravg|), dR = |Rn - Rr|, Imin, Vmin = min |V|, devmax, k, has_rec, sign_ok."""
    raw = raw.copy()
    ab = list(zip(raw.A, raw.B))
    mn = list(zip(raw.M, raw.N))
    # sign convention: swapping electrodes inside a dipole flips the sign of R
    sgn = np.where(raw.A < raw.B, 1, -1) * np.where(raw.M < raw.N, 1, -1)
    d1 = [tuple(sorted(x)) for x in ab]
    d2 = [tuple(sorted(x)) for x in mn]
    raw['is_normal'] = [x <= y for x, y in zip(d1, d2)]
    raw['key'] = [quad_key(*r) for r in raw[['A', 'B', 'M', 'N']].itertuples(index=False)]
    raw['Rc'] = raw['R'] * sgn                                    # R in the canonical orientation
    raw['absV'] = raw['V'].abs()
    nor = raw[raw.is_normal].drop_duplicates('key').set_index('key')
    rec = raw[~raw.is_normal].drop_duplicates('key').set_index('key')
    out = pd.DataFrame(index=nor.index.union(rec.index))
    out['Rn'] = nor['Rc']
    out['Rr'] = rec['Rc']
    out['has_rec'] = out['Rn'].notna() & out['Rr'].notna()
    out['Ravg'] = out[['Rn', 'Rr']].mean(axis=1)                 # one of them only if no reciprocal
    out['sign_ok'] = ~out['has_rec'] | (np.sign(out['Rn']) == np.sign(out['Rr']))
    out['dR'] = (out['Rn'] - out['Rr']).abs()
    out['e'] = (out['Rn'] - out['Rr']) / out['Ravg'].abs()
    out['Imin'] = pd.concat([nor['I'], rec['I']], axis=1).min(axis=1)
    out['Vmin'] = pd.concat([nor['absV'], rec['absV']], axis=1).min(axis=1)
    out['devmax'] = pd.concat([nor['dev'], rec['dev']], axis=1).max(axis=1)
    out['k'] = nor['k'].combine_first(rec['k'])
    out.index.name = 'key'
    return out


# --------------------------------------------------------------------------------------------------
# 3. filter chain
# --------------------------------------------------------------------------------------------------
@dataclass
class FilterConfig:
    """Thresholds of the filter chain (defaults = the plan of 2026-12-17)."""
    i_min_ma: float = 1.0            # zero / failed injection
    v_min_mv: float = 1.0            # small potentials (median reciprocal error 24 % below 1 mV on NC)
    recip_max: float = 0.10          # |e| above 10 % -> dropped
    dev_max_pct: float = 5.0         # stacking deviation
    k_max_m: float | None = 500.0    # |k| above -> dropped (None = off)
    require_reciprocal: bool = True  # a pair without a valid reciprocal is dropped
    bad_electrode_factor: float = 2.0  # electrode failure rate > factor x median rate -> its quadrupoles dropped
    bad_electrodes: tuple = ()       # extra electrodes dropped by hand
    common_frac: float = 0.8         # keep a quadrupole only if it passes in >= this share of the surveys


def failure_rates(pairs_by_survey):
    """Share of the pairs using each electrode that fail at the current / sign test, max over surveys."""
    rates = {}
    for pairs in pairs_by_survey.values():
        bad = (pairs['Imin'] < 1.0) | pairs['Imin'].isna() | ~pairs['sign_ok']
        el = pd.DataFrame(list(pairs.index), index=pairs.index, columns=list('abmn'))
        cnt, nbad = {}, {}
        for c in 'abmn':
            cnt_c = el[c].value_counts()
            bad_c = el.loc[bad, c].value_counts()
            for e, v in cnt_c.items():
                cnt[e] = cnt.get(e, 0) + v
                nbad[e] = nbad.get(e, 0) + bad_c.get(e, 0)
        for e in cnt:
            rates[e] = max(rates.get(e, 0.0), nbad[e] / cnt[e])
    return pd.Series(rates).sort_index()


def bad_electrodes(pairs_by_survey, factor=2.0, extra=()):
    """Electrodes whose failure rate exceeds ``factor`` x the median rate (and is > 1 %), plus ``extra``."""
    r = failure_rates(pairs_by_survey)
    thr = max(factor * float(r.median()), 0.01)
    return sorted(set(int(e) for e in r[r > thr].index) | set(int(e) for e in extra))


def flag_pairs(pairs, cfg: FilterConfig, bad_elec=()):
    """DataFrame (index = pair key) with bool 'ok' and the first failing 'reason' ('' when ok)."""
    tests = [
        ('current', (pairs['Imin'] < cfg.i_min_ma) | pairs['Imin'].isna()),
        ('small_V', pairs['Vmin'] < cfg.v_min_mv),
        ('no_reciprocal', ~pairs['has_rec'] if cfg.require_reciprocal else pd.Series(False, index=pairs.index)),
        ('sign_flip', ~pairs['sign_ok']),
        ('reciprocal', pairs['e'].abs() > cfg.recip_max),
        ('stacking', pairs['devmax'] > cfg.dev_max_pct),
    ]
    if cfg.k_max_m is not None:
        tests.append(('k', pairs['k'].abs() > cfg.k_max_m))
    if len(bad_elec):
        be = set(bad_elec)
        tests.append(('bad_electrode', pd.Series([bool(be & set(k)) for k in pairs.index], index=pairs.index)))
    reason = pd.Series('', index=pairs.index, dtype=object)
    for name, mask in tests:
        mask = mask.fillna(False).astype(bool)
        reason[(reason == '') & mask] = name
    return pd.DataFrame({'ok': reason == '', 'reason': reason})


# --------------------------------------------------------------------------------------------------
# 4. error model
# --------------------------------------------------------------------------------------------------
def fit_error_model(pairs, quantile=0.68, nbins=15, min_per_bin=20):
    """(a [ohm], b [-]) of sigma_R = a + b |R|, fitted to the ``quantile`` of |R_n - R_r| in bins of log|R|
    (pairs with a valid reciprocal only). Least squares with a >= 0 (a refitted as 0 when negative)."""
    p = pairs[pairs['has_rec'] & pairs['sign_ok'] & pairs['dR'].notna() & (pairs['Ravg'].abs() > 0)]
    if len(p) < max(2 * min_per_bin, 10):
        raise ValueError(f"too few reciprocal pairs to fit an error model ({len(p)})")
    R = p['Ravg'].abs()
    nb = int(min(nbins, max(2, len(p) // min_per_bin)))
    bins = pd.qcut(np.log10(R), nb, duplicates='drop')
    q = p['dR'].groupby(bins, observed=True).quantile(quantile)
    Rm = R.groupby(bins, observed=True).median()
    A = np.vstack([np.ones(len(Rm)), Rm.values]).T
    a, b = np.linalg.lstsq(A, q.values, rcond=None)[0]
    if a < 0:
        a = 0.0
        b = float(np.dot(Rm.values, q.values) / np.dot(Rm.values, Rm.values))
    return float(a), float(max(b, 0.0))


def sigma_rel(R, a, b, model_pct=0.0):
    """Relative error sigma / |R| per datum: measurement a + b|R| (reciprocals) and model term model_pct %."""
    R = np.abs(np.asarray(R, dtype=float))
    meas = (a + b * R) / R
    return np.sqrt(meas ** 2 + (model_pct / 100.0) ** 2)


# --------------------------------------------------------------------------------------------------
# 5. time correlation
# --------------------------------------------------------------------------------------------------
def error_matrix(pairs_by_survey, flags_by_survey=None):
    """DataFrame quadrupole key x survey of the signed relative reciprocal error (NaN where flagged/absent)."""
    cols = {}
    for s, p in pairs_by_survey.items():
        e = p['e'].where(p['has_rec'] & p['sign_ok'])
        if flags_by_survey is not None:
            e = e.where(flags_by_survey[s]['ok'].reindex(e.index).fillna(False).astype(bool))
        cols[s] = e
    return pd.DataFrame(cols)


def time_correlation(E, min_pairs=50):
    """Spearman correlation between surveys of the errors of the same quadrupole (columns of ``E``)."""
    return E.corr(method='spearman', min_periods=min_pairs)


def time_inflation(C, clip_min=1.0):
    """Variance factor per survey = row sum of the survey x survey correlation matrix (negative and NaN
    entries counted as 0): for a quadrupole whose error correlates with the same quadrupole in other
    surveys, the stacked data hold that error several times; n / n_eff = sum_j rho_ij for equal variances."""
    Cp = C.clip(lower=0).fillna(0.0).copy()
    for s in Cp.index:
        Cp.loc[s, s] = 1.0
    return Cp.sum(axis=1).clip(lower=clip_min)


# --------------------------------------------------------------------------------------------------
# 6. one number per survey + the whole pipeline
# --------------------------------------------------------------------------------------------------
def survey_error_pct(pairs, ok, a, b, model_pct, inflation=1.0):
    """Equivalent relative error [%] of a survey: RMS over the kept pairs of sigma_rel, x sqrt(inflation)."""
    R = pairs.loc[ok[ok].index, 'Ravg'].abs()
    R = R[R > 0]
    if R.empty:
        return float('nan')
    s = sigma_rel(R.values, a, b, model_pct)
    return float(np.sqrt(np.mean(s ** 2)) * np.sqrt(inflation) * 100.0)


@dataclass
class ErrorModel:
    surveys: list
    report: pd.DataFrame                        # one row per survey
    keep_keys: dict                             # survey -> set of quad keys kept
    time_corr: pd.DataFrame
    bad_electrodes: list
    pairs: dict = field(repr=False, default_factory=dict)
    model_pct: float = 0.0

    def error_pct(self, survey):
        return float(self.report.loc[survey, 'err_pct'])

    def row_error_pct(self, survey, tldat_file):
        """Relative error [%] of every data row of ``tldat_file`` (a pygimli .tldat/.dat, rows in file order,
        as pyCATHY reads them): sqrt((a + b|R|)^2 / R^2 + model^2) x sqrt(inflation) of survey ``survey``,
        with R the normal/reciprocal mean of the row's pair. A row without a pair (not filtered with
        ``keep_keys``) gets the survey's equivalent error. Pass the result as ``data_err`` with
        ``data_err_unit = 'percent'`` (pyCATHY make_data_cov: one value per datum)."""
        r = self.report.loc[survey]
        keys = tldat_keys(tldat_file)
        R = self.pairs[survey]['Ravg'].abs().reindex(keys).to_numpy(dtype=float)
        out = np.full(len(keys), self.error_pct(survey))
        ok = np.isfinite(R) & (R > 0)
        out[ok] = sigma_rel(R[ok], r['a_ohm'], r['b_pct'] / 100.0, self.model_pct) \
            * np.sqrt(r['inflation']) * 100.0
        return out


def tldat_keys(tldat_file):
    """``quad_key`` of every data row of a pygimli .tldat/.dat file, in file order."""
    with open(tldat_file) as f:
        lines = f.read().split('\n')
    nel = int(lines[0].split()[0])
    i0 = 2 + nel
    ndat = int(lines[i0].split()[0])
    cols = lines[i0 + 1].lstrip('#').split()
    ia, ib, im, i_n = (cols.index(c) for c in ('a', 'b', 'm', 'n'))
    rows = [l.split() for l in lines[i0 + 2:i0 + 2 + ndat] if l.strip()]
    return [quad_key(*(float(r[i]) for i in (ia, ib, im, i_n))) for r in rows]


def raw_csv(raw_dir, survey, prefix='st5t'):
    return os.path.join(raw_dir, f"{prefix}{int(survey):02d}.csv")


def electrodes_for(raw_dir, survey, prefix='st5t'):
    """Electrode positions of a survey from its processed file (<raw_dir>/procdata/<prefix>XX.tldat or .dat),
    None if there is none."""
    from ert_data import read_electrodes
    for ext in ('.tldat', '.dat'):
        f = os.path.join(raw_dir, 'procdata', f"{prefix}{int(survey):02d}{ext}")
        if os.path.isfile(f):
            return read_electrodes(f)
    return None


def build_error_model(raw_dir, surveys, cfg: FilterConfig | None = None, model_pct=5.0,
                      time_corr=True, prefix='st5t', elecs='auto'):
    """Run the whole pipeline on the raw csv files of ``surveys`` (ints). Returns an ``ErrorModel``;
    ``report`` columns: n_pairs, n_rec, a_ohm, b_pct, recip_med_pct, recip_p90_pct, n_kept, inflation,
    err_meas_pct (reciprocal part only), err_pct (what the DA uses), plus one n_<reason> column per test."""
    cfg = cfg or FilterConfig()
    # ``elecs``: 'auto' = positions from procdata/ (half-space k of the real layout), an (n, 3) array, or None
    # (instrument k: wrong for the 3D array, see read_raw_survey)
    def _el(s):
        return electrodes_for(raw_dir, s, prefix) if isinstance(elecs, str) and elecs == 'auto' else elecs
    pairs = {s: pair_reciprocals(read_raw_survey(raw_csv(raw_dir, s, prefix), _el(s))) for s in surveys}
    bad_el = bad_electrodes(pairs, cfg.bad_electrode_factor, cfg.bad_electrodes) \
        if cfg.bad_electrode_factor else sorted(cfg.bad_electrodes)
    flags = {s: flag_pairs(p, cfg, bad_el) for s, p in pairs.items()}
    # common set: a quadrupole kept in a survey only if it passes in >= common_frac of the surveys
    okm = pd.DataFrame({s: f['ok'] for s, f in flags.items()}).fillna(False).astype(bool)
    common = okm.mean(axis=1) >= cfg.common_frac
    E = error_matrix(pairs, flags)
    C = time_correlation(E) if (time_corr and len(surveys) > 1) else \
        pd.DataFrame(np.eye(len(surveys)), index=list(surveys), columns=list(surveys))
    infl = time_inflation(C) if time_corr else pd.Series(1.0, index=list(surveys))
    rows, keep = [], {}
    for s in surveys:
        p, f = pairs[s], flags[s]
        ok = f['ok'] & common.reindex(f.index).fillna(False)
        keep[s] = set(ok[ok].index)
        a, b = fit_error_model(p)
        ev = (p['e'].abs().where(p['has_rec'] & p['sign_ok'])) * 100
        row = dict(survey=s, n_pairs=len(p), n_rec=int(p['has_rec'].sum()), a_ohm=a, b_pct=b * 100,
                   recip_med_pct=float(np.nanmedian(ev)), recip_p90_pct=float(np.nanpercentile(ev.dropna(), 90)),
                   n_kept=int(ok.sum()), inflation=float(infl.get(s, 1.0)),
                   err_meas_pct=survey_error_pct(p, ok, a, b, 0.0),
                   err_pct=survey_error_pct(p, ok, a, b, model_pct, float(infl.get(s, 1.0))))
        for r, n in f['reason'].value_counts().items():
            if r:
                row[f'n_{r}'] = int(n)
        rows.append(row)
    rep = pd.DataFrame(rows).set_index('survey').fillna(0)
    return ErrorModel(list(surveys), rep, keep, C, bad_el, pairs, model_pct=model_pct)


def plot_report(em: ErrorModel, png):
    """Quality figure: reciprocal error (median, p90) and the DA error per survey; kept pairs per survey."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    r = em.report
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    x = r.index.values
    ax[0].vlines(x, r['recip_med_pct'], r['recip_p90_pct'], color='0.7', lw=2, label='median - p90 reciprocal')
    ax[0].plot(x, r['recip_med_pct'], 'o', color='C0', label='median reciprocal')
    ax[0].plot(x, r['err_meas_pct'], 's-', color='C2', ms=4, label='fit a + b|R| (RMS, kept pairs)')
    ax[0].plot(x, r['err_pct'], 'D-', color='C3', ms=4, label='DA error (+ model term, x sqrt(inflation))')
    ax[0].set_yscale('log'); ax[0].set_xlabel('survey'); ax[0].set_ylabel('relative error [%]')
    ax[0].legend(fontsize=8); ax[0].set_title('Error per survey')
    ax[1].bar(x, r['n_kept'], color='C0'); ax[1].set_xlabel('survey'); ax[1].set_ylabel('pairs kept')
    ax[1].set_title(f"Kept after filtering (bad electrodes: {em.bad_electrodes})")
    fig.tight_layout(); fig.savefig(png, dpi=120); plt.close(fig)
    return png


if __name__ == '__main__':     # quality report of the NC data: python ert_error_model.py [out_dir]
    import sys
    import project_paths as PP
    P = PP.get()
    raw = os.path.join(P.root_str, 'data', '3d', 'st5NC')
    out = sys.argv[1] if len(sys.argv) > 1 else '.'
    em = build_error_model(raw, list(range(1, 23)))
    pd.set_option('display.width', 200)
    print(em.report.round(3).to_string())
    print('bad electrodes:', em.bad_electrodes)
    em.report.to_csv(os.path.join(out, 'ert_error_report_st5NC.csv'))
    print('figure:', plot_report(em, os.path.join(out, 'ert_error_report_st5NC.png')))
