# =============================================================================
# Hypotheses: question, variants, verdict rules, table, figures.   (framework: hyp_common.py)
# =============================================================================
#   H1  unbiased prior centred + open loop calibrated        run_hyp1.py   summarise_hyp1.py   plot_hyp1.py
#   H2  EnKF vs PF                                            run_hyp2.py   summarise_hyp2.py   plot_hyp2.py
#   H3  scenario ladder (which parameter group breaks it)     run_hyp3.py   summarise_hyp3.py   plot_hyp3.py
#   H4  initial-condition prior: per layer vs one scalar      run_hyp4.py   summarise_hyp4.py   plot_hyp4.py
#   H5  remedies of the collapse (N, inflation, PF jitter)    run_hyp5.py   summarise_hyp5.py   plot_hyp5.py
# H6.. are not written yet (H4 does not cover material / uniform / water-table height: not exposed by da_ert_synthetic.py): add a class here, register it in HYPS and add the
# three one-line scripts (copy run_hyp2.py / summarise_hyp2.py / plot_hyp2.py).
#
# THRESH are RULES OF THUMB, not results: change them here. A metric is called BETTER / WORSE only by the seed rule of
# hyp_common.decide(); absolute checks (H1) print PASS / FAIL with "(indicative)" when fewer than MIN_SEEDS seeds exist.
# =============================================================================
import os

import numpy as np
import pandas as pd

import hyp_common as C

THRESH = dict(
    prior_tol_sigma=0.2,                 # H1: |offset of the sampled prior mean| in prior sigmas (prior_bias_check --tol)
    # H1 open loop. The twin truth is the CENTRE of the unbiased prior, not a draw from it: the error of the ensemble mean
    # is then only the sampling noise sigma/sqrt(N), so a healthy unbiased open loop has spread/RMSE ~ sqrt(N) (N=16: 4, measured
    # 3.76) and coverage ABOVE its nominal. Too wide is therefore not a failure; too narrow or biased is.
    ol_coverage_tol=0.05,                # coverage may be at most this far below its nominal 0.9 (N-1)/(N+1)
    ol_spread_skill_frac=0.5,            # spread/RMSE must be at least this fraction of sqrt(N)
    min_coverage_effect=0.05,            # H3, H5: a coverage change smaller than this is never called a finding
)
SPREAD_SKILL_TARGET = 1.0                           # coverage target: 0.9 (N-1)/(N+1) per N, column 'cov_target' (hyp_common.coverage_nominal)
SW = 'sw_all_'


def raw_diff(df, col, group_col, base, other, key=('scenario', 'seed')):
    """(mean, std, n) over the keys of the raw difference other - base of col."""
    if df.empty or col not in df.columns:
        return np.nan, np.nan, 0
    t = C.per_key(df, col, group_col, key)
    if base not in t.columns or other not in t.columns:
        return np.nan, np.nan, 0
    d = (t[other] - t[base]).dropna()
    return (float(d.mean()) if len(d) else np.nan, float(d.std(ddof=1)) if len(d) > 1 else np.nan, len(d))


def diff_text(m, s, n):
    """Readable difference: no pair / one seed (no spread) / mean +- seed std."""
    if n == 0 or not np.isfinite(m):
        return 'no paired runs'
    return f'{m:+.3g}, one seed (no spread)' if n == 1 or not np.isfinite(s) else f'{m:+.3g} +- {s:.2g}, n={n}'


def item(name, verdict, detail=''):
    return dict(item=name, verdict=verdict, detail=detail)


# -----------------------------------------------------------------------------
# H1: is the unbiased prior centred, and is the open loop calibrated?
# -----------------------------------------------------------------------------
class H1(C.Hyp):
    id, slug = 1, 'prior_centred'
    title = 'Unbiased prior centred, open loop calibrated'
    question = ("With --prior-bias none, is the sampled prior centred on the truth (static check), and does the "
                "open-loop ensemble cover it (coverage at least its nominal 0.9 (N-1)/(N+1), spread/RMSE about sqrt(N))?")
    default_scenarios = ['ic']

    def variants(self, o):
        return [C.Variant('unbiased', 'unbiased prior', self.scenarios(o), ['enkf', 'pf'], prior_bias='none',
                          note='open loop = the calibration test; EnKF and PF runs give the context')]

    def static_commands(self, o, rdir):
        pb, ob = os.path.join(rdir, 'prior_bias.csv'), os.path.join(rdir, 'offset_budget.csv')
        ns = sorted({16, 32, 64, o.nens})
        return [('prior_bias', ['prior_bias_check.py', '--case', o.case, '--csv', pb, '--tol', str(THRESH['prior_tol_sigma'])], pb),
                ('offset_budget', ['mean_offset_budget.py', '--case', o.case, '--n', *map(str, ns), '--n-eff', '12', '2',
                                   '--csv', ob], ob)]

    def _static(self, rdir):
        p = os.path.join(rdir, 'prior_bias.csv')
        if not os.path.isfile(p):
            return item('static prior check', 'INCONCLUSIVE', '(prior_bias.csv missing: run run_hyp1.py)')
        d = pd.read_csv(p)
        if {'param', 'group'} <= set(d.columns):                   # the same prior appears in every scenario that perturbs it
            d = d.drop_duplicates(['param', 'group'])
        if 'bias_sigma' not in d.columns:
            return item('static prior check', 'INCONCLUSIVE', f'(no bias_sigma column in {p})')
        b = d['bias_sigma'].abs()
        worst = d.loc[b.idxmax()] if len(d) else None
        tol = THRESH['prior_tol_sigma']
        bad = d[b > tol]
        label = (str(worst['param']) + ('' if pd.isna(worst['group']) else f"[{int(worst['group'])}]")) if worst is not None else ''
        if len(bad):
            return item('static prior check', 'FAIL', f"{len(bad)} of {len(d)} entries off-centre by more than {tol} sigma (largest {b.max():.3f}: {label})")
        return item('static prior check', 'PASS', f"largest |offset| {b.max():.3f} sigma ({label}) <= {tol}; noise floor of one N=32 run is about 0.35 sigma")

    def _dynamic(self, df):
        need = [SW + 'coverage_ol', SW + 'spread_skill_ol']
        if df.empty:
            return item('open-loop calibration', 'INCONCLUSIVE', '(no scored runs yet)')
        if any(c not in df.columns for c in need):
            return item('open-loop calibration', 'INCONCLUSIVE',
                        '(summary.csv has no open-loop calibration columns: rerun run_hyp1.py, finished runs are only re-scored)')
        ol = df.drop_duplicates(['scenario', 'seed'])               # one open loop per scenario and seed
        cov, ss, n = ol[need[0]].mean(), ol[need[1]].mean(), ol['seed'].nunique()
        nom = float(ol['cov_target'].mean()) if 'cov_target' in ol.columns else 0.9
        N = float(ol['nens'].mean()) if 'nens' in ol.columns else np.nan
        exp_ss = float(np.sqrt(N)) if np.isfinite(N) else np.nan     # truth = prior centre: only the sampling noise of the mean is left
        lo_ss = THRESH['ol_spread_skill_frac'] * exp_ss
        why = []
        if cov < nom - THRESH['ol_coverage_tol']:
            why.append(f"coverage {cov:.3f} < nominal {nom:.3f} - {THRESH['ol_coverage_tol']} (truth not covered: too narrow or biased)")
        if np.isfinite(lo_ss) and ss < lo_ss:
            why.append(f"spread/RMSE {ss:.3f} < {lo_ss:.2f} = {THRESH['ol_spread_skill_frac']} sqrt(N) (error of the mean above sampling noise: too narrow or biased)")
        note = '' if n >= C.MIN_SEEDS else f" (indicative: {n} < {C.MIN_SEEDS} seeds)"
        return item('open-loop calibration', ('PASS' if not why else 'FAIL') + note,
                    f"coverage {cov:.3f} (nominal {nom:.3f}; above it is expected: truth = prior centre), "
                    f"spread/RMSE {ss:.3f} (expected about sqrt(N) = {exp_ss:.2f}), n seeds {n}" + ('' if not why else '; ' + '; '.join(why)))

    def verdict(self, df, o, rdir):
        s, d = self._static(rdir), self._dynamic(df)
        items = [s, d]
        for da, g in (df.groupby('da') if len(df) else []):
            items.append(item(f'{da} coverage (context)', 'INFO', f"{g[SW + 'coverage'].mean():.3f}, spread/RMSE {g[SW + 'spread_skill'].mean():.3f}"))
        v = [s['verdict'].split()[0], d['verdict'].split()[0]]
        overall = ('PASS: prior centred and open loop calibrated' if v == ['PASS', 'PASS'] else
                   'FAIL: ' + ', '.join(i['item'] for i in (s, d) if i['verdict'].startswith('FAIL')) if 'FAIL' in v else
                   'INCONCLUSIVE: ' + ', '.join(i['item'] for i in (s, d) if i['verdict'].startswith('INCONCLUSIVE')))
        return dict(overall=overall, items=items)

    def table(self, df):
        return C.agg_table(df, ['scenario', 'da'], [SW + c for c in ('coverage', 'spread_skill', 'crps', 'skill_vs_ol')]
                           + [SW + c + '_ol' for c in ('coverage', 'spread_skill', 'rmse')])

    def plot(self, df, o, rdir):
        out = []
        if len(df):
            ol = df.drop_duplicates(['scenario', 'seed']).assign(group='open loop')
            out.append(C.plot_groups(ol, [dict(col=SW + 'coverage_ol', label='open-loop 90 % coverage', target='cov_target'),
                                          dict(col=SW + 'spread_skill_ol', label='open-loop spread / RMSE', target=SPREAD_SKILL_TARGET),
                                          dict(col=SW + 'rmse_ol', label='open-loop RMSE sw', target=None)],
                                     os.path.join(rdir, 'plot_open_loop_calibration.png'), 'H1 open loop, unbiased prior'))
            out.append(C.plot_groups(df.assign(group=df['da']), [dict(col=SW + 'coverage', label='DA 90 % coverage', target='cov_target'),
                                                                dict(col=SW + 'spread_skill', label='DA spread / RMSE', target=SPREAD_SKILL_TARGET),
                                                                dict(col=SW + 'skill_vs_ol', label='skill vs open loop', target=0.0)],
                                     os.path.join(rdir, 'plot_da_calibration.png'), 'H1 DA runs, unbiased prior'))
        out += self._plot_offsets(rdir)
        return out

    def _plot_offsets(self, rdir):
        p = os.path.join(rdir, 'prior_bias.csv')
        if not os.path.isfile(p):
            return []
        d = pd.read_csv(p)
        if {'param', 'group'} <= set(d.columns):
            d = d.drop_duplicates(['param', 'group'])
        if 'bias_sigma' not in d.columns or d.empty:
            return []
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        lab = d['param'].astype(str) + d['group'].map(lambda g: '' if pd.isna(g) else f'[{int(g)}]')
        fig, ax = plt.subplots(figsize=(6, 0.28 * len(d) + 1.2))
        ax.barh(lab, d['bias_sigma'])
        tol = THRESH['prior_tol_sigma']
        ax.axvspan(-tol, tol, color='gray', alpha=0.2)
        ax.set_xlabel('offset of the sampled prior mean / prior sigma')
        ax.set_title('H1 static prior check (gray = tolerance)', fontsize=10)
        fig.tight_layout()
        out = os.path.join(rdir, 'plot_prior_offsets.png')
        fig.savefig(out, dpi=130)
        plt.close(fig)
        return [out]


# -----------------------------------------------------------------------------
# H2: EnKF vs PF
# -----------------------------------------------------------------------------
H2_METRICS = [  # column, kind, target, label
    (SW + 'crps', 'lower', None, 'CRPS sw (primary)'),
    (SW + 'coverage', 'closer', 'cov_target', '90 % coverage'),
    (SW + 'spread_skill', 'closer', SPREAD_SKILL_TARGET, 'spread / RMSE'),
    (SW + 'skill_vs_ol', 'higher', None, 'skill vs open loop'),
    ('frac_truth_in_90', 'higher', None, 'parameters: truth in 90 % range'),
    ('mean_contraction', 'lower', None, 'parameters: contraction'),
]


class H2(C.Hyp):
    id, slug = 2, 'algo'
    title = 'EnKF vs particle filter'
    question = 'With an unbiased prior, which filter gives the better calibrated and more accurate ensemble (paired by seed)?'
    default_scenarios = ['ic_Ks_upd']

    def variants(self, o):
        return [C.Variant('algo', 'EnKF and PF', self.scenarios(o), ['enkf', 'pf'], prior_bias='none')]

    def verdict(self, df, o, rdir):
        items, prim = [], []
        for sc in (sorted(df['scenario'].unique()) if len(df) else []):
            d = df[df['scenario'] == sc]
            for col, kind, target, label in H2_METRICS:
                res, _, _, n = C.compare(d, col, kind, 'da', 'enkf', 'pf', target)
                m, s, _ = raw_diff(d, col, 'da', 'enkf', 'pf')
                win = {'better': 'pf', 'worse': 'enkf'}.get(res, 'INCONCLUSIVE')
                items.append(item(f'{sc}: {label}', win, f"(pf - enkf: {diff_text(m, s, n)})"))
                if col == SW + 'crps':
                    prim.append(f"{sc}: {win}")
        return dict(overall=('; '.join(prim) + ' (on CRPS sw)') if prim else 'INCONCLUSIVE: no scored runs yet', items=items)

    def table(self, df):
        return C.agg_table(df, ['scenario', 'da'], [m[0] for m in H2_METRICS] + [SW + 'rmse'])

    def plot(self, df, o, rdir):
        if df.empty:
            return []
        multi = df['scenario'].nunique() > 1
        fr = df.assign(group=df['scenario'] + ':' + df['da'] if multi else df['da'])
        ms = [dict(col=c, label=lab, target=t) for c, _, t, lab in H2_METRICS]
        return [C.plot_groups(fr, ms, os.path.join(rdir, 'plot_algo.png'), 'H2 EnKF vs PF (one point per seed, bar = mean)')]


# -----------------------------------------------------------------------------
# H3: scenario ladder (with / without parameter updates)
# -----------------------------------------------------------------------------
LADDER = ['ic', 'ic_Ks_upd', 'ic_VGP_Ks_upd', 'full_upd']
H3_METRICS = [
    (SW + 'coverage', 'closer', 'cov_target', '90 % coverage (primary)'),
    (SW + 'spread_skill', 'closer', SPREAD_SKILL_TARGET, 'spread / RMSE'),
    (SW + 'crps', 'lower', None, 'CRPS sw'),
    (SW + 'skill_vs_ol', 'higher', None, 'skill vs open loop'),
]


class H3(C.Hyp):
    id, slug = 3, 'scenarios'
    title = 'Scenario ladder: which parameter group breaks the calibration'
    question = ('Going ic -> ic_Ks_upd -> ic_VGP_Ks_upd -> full_upd (more parameters updated), at which rung does '
                'calibration clearly get worse (seed rule), for each filter?')
    default_scenarios = LADDER

    def variants(self, o):
        return [C.Variant('ladder', 'scenario ladder', self.scenarios(o), ['enkf', 'pf'], prior_bias='none')]

    def verdict(self, df, o, rdir):
        if df.empty:
            return dict(overall='INCONCLUSIVE: no scored runs yet', items=[])
        present = set(df['scenario'])
        order = [s for s in (self.scenarios(o) if o.scenarios else LADDER) if s in present] + sorted(present - set(LADDER) - set(o.scenarios or []))
        items, breaks = [], []
        for da in sorted(df['da'].unique()):
            d = df[df['da'] == da]
            hit = None
            for prev, cur in zip(order[:-1], order[1:]):
                dd = d[d['scenario'].isin([prev, cur])]
                res, _, _, n = C.compare(dd, SW + 'coverage', 'closer', 'scenario', prev, cur, 'cov_target', key=('seed',),
                                          min_effect=THRESH['min_coverage_effect'])
                parts = []
                for col, _, _, lab in H3_METRICS:
                    m, s_, k = raw_diff(dd, col, 'scenario', prev, cur, key=('seed',))
                    parts.append(f"{lab.split(' (')[0]} {m:+.3g}" if k else f"{lab.split(' (')[0]} n/a")
                verdict = {'worse': 'WORSE', 'better': 'BETTER'}.get(res, 'INCONCLUSIVE') if n else 'NOT RUN'
                items.append(item(f'{cur} vs {prev} ({da})', verdict, f"{', '.join(parts)}; n={n}"))
                if res == 'worse' and hit is None:
                    hit = cur
            breaks.append(f"{da}: " + (f"first clear loss at {hit}" if hit else 'no rung clearly worse than the previous one'))
        return dict(overall='; '.join(breaks) + ' (coverage, seed rule; missing rungs are skipped)', items=items)

    def table(self, df):
        t = C.agg_table(df, ['scenario', 'da'], [m[0] for m in H3_METRICS] + ['frac_truth_in_90', 'mean_contraction'])
        if t.empty:
            return t
        rank = {s: i for i, s in enumerate(LADDER)}
        return t.sort_values(['da', 'scenario'], key=lambda c: c.map(rank).fillna(99) if c.name == 'scenario' else c).reset_index(drop=True)

    def plot(self, df, o, rdir):
        if df.empty:
            return []
        rank = {s: i for i, s in enumerate(LADDER)}
        fr = df.assign(group=df['scenario'] + ':' + df['da'], _r=df['scenario'].map(rank).fillna(99)).sort_values(['da', '_r'])
        ms = [dict(col=c, label=lab, target=t) for c, _, t, lab in H3_METRICS + [('frac_truth_in_90', 'higher', None, 'parameters: truth in 90 % range')]]
        return [C.plot_groups(fr, ms, os.path.join(rdir, 'plot_ladder.png'), 'H3 scenario ladder (one point per seed, bar = mean)')]


# -----------------------------------------------------------------------------
# H4: initial-condition prior representation
# -----------------------------------------------------------------------------
H4_OL = [(SW + 'rmse_ol', 'lower', None, 'open-loop RMSE sw'), (SW + 'coverage_ol', 'closer', 'cov_target', 'open-loop coverage')]
H4_DA = [(SW + 'crps', 'lower', None, 'CRPS sw (primary)'), (SW + 'coverage', 'closer', 'cov_target', '90 % coverage'),
         (SW + 'skill_vs_ol', 'higher', None, 'skill vs open loop')]


class H4(C.Hyp):
    id, slug = 4, 'initial_condition'
    title = 'Initial-condition prior: per layer vs one scalar'
    question = ('Does representing the initial pressure head per layer group (prior centred on ic_true) give a better '
                'ensemble than one scalar for every layer (--ic-prior-mean, the old offset prior)?')
    default_scenarios = ['ic']

    def variants(self, o):
        sc = self.scenarios(o)
        return [C.Variant('layer', 'per layer group (default)', sc, ['enkf', 'pf'], prior_bias='none', ic_base=False),
                C.Variant('scalar', 'one scalar -1.5 m', sc, ['enkf', 'pf'], prior_bias='none', extra='--ic-prior-mean -1.5', ic_base=False,
                          note='one scalar is NOT centred on the truth in any layer (ic_true = -2.4, -1.3, -1.15): representation + offset error'),
                C.Variant('spatial', 'layer offsets (sd 0.05) + correlated field (sd 0.5 m, 1 m)', sc, ['enkf', 'pf'], prior_bias='none',
                          extra='--ic-sigma 0.05 --ic-field-sigma 0.5 --ic-field-corr-len 1.0', ic_base=False,
                          note='a layer-constant prior ties every node of a layer together: the ERT block (6.5 % of the nodes) then moves the whole domain')]

    def verdict(self, df, o, rdir):
        if df.empty or not {'layer', 'scalar'} <= set(df['variant']):
            return dict(overall='INCONCLUSIVE: need both variants scored', items=[])
        items = []
        ol = df.drop_duplicates(['variant', 'scenario', 'seed'])
        rows = [(ol, c, k, t, lab, 'open loop') for c, k, t, lab in H4_OL]
        for da in sorted(df['da'].unique()):
            rows += [(df[df['da'] == da], c, k, t, lab, da) for c, k, t, lab in H4_DA]
        prim = []
        for d, col, kind, target, lab, who in rows:
            res, _, _, n = C.compare(d, col, kind, 'variant', 'layer', 'scalar', target)
            m, s_, k = raw_diff(d, col, 'variant', 'layer', 'scalar')
            win = {'better': 'scalar', 'worse': 'layer'}.get(res, 'INCONCLUSIVE')
            items.append(item(f'{who}: {lab}', win, f"(scalar - layer: {diff_text(m, s_, k)})"))
            if col == SW + 'crps':
                prim.append(f"{who}: {win}")
        if 'spatial' in set(df['variant']):          # spatial vs layer; its open loop has another prior, so DA metrics only
            for da in sorted(df.loc[df['variant'] == 'spatial', 'da'].unique()):
                d = df[(df['da'] == da) & df['variant'].isin(['layer', 'spatial'])]
                for col, kind, target, lab in H4_DA:
                    res, _, _, n = C.compare(d, col, kind, 'variant', 'layer', 'spatial', target)
                    m, s_, k = raw_diff(d, col, 'variant', 'layer', 'spatial')
                    win = {'better': 'spatial', 'worse': 'layer'}.get(res, 'INCONCLUSIVE')
                    items.append(item(f'{da}: {lab} (spatial vs layer)', win, f"(spatial - layer: {diff_text(m, s_, k)})"))
        return dict(overall=('better on CRPS sw -> ' + '; '.join(prim)) if prim else 'INCONCLUSIVE', items=items)

    def table(self, df):
        return C.agg_table(df, ['variant', 'da'], [m[0] for m in H4_DA] + [m[0] for m in H4_OL])

    def plot(self, df, o, rdir):
        if df.empty:
            return []
        ol = df.drop_duplicates(['variant', 'scenario', 'seed']).assign(group=lambda d: d['variant'])
        out = [C.plot_groups(ol, [dict(col=c, label=lab, target=t) for c, _, t, lab in H4_OL],
                             os.path.join(rdir, 'plot_ic_open_loop.png'), 'H4 open loop: layer vs scalar IC prior')]
        out.append(C.plot_groups(df.assign(group=df['variant'] + ':' + df['da']), [dict(col=c, label=lab, target=t) for c, _, t, lab in H4_DA],
                                 os.path.join(rdir, 'plot_ic_da.png'), 'H4 DA runs: layer vs scalar IC prior'))
        return out


# -----------------------------------------------------------------------------
# H5: remedies of the collapse
# -----------------------------------------------------------------------------
H5_METRICS = [
    (SW + 'coverage', 'closer', 'cov_target', '90 % coverage (primary)'),
    (SW + 'spread_skill', 'closer', SPREAD_SKILL_TARGET, 'spread / RMSE'),
    ('frac_truth_in_90', 'higher', None, 'parameters: truth in 90 % range'),
    ('mean_contraction', 'lower', None, 'parameters: contraction'),
    (SW + 'skill_vs_ol', 'higher', None, 'skill vs open loop'),
]


class H5(C.Hyp):
    id, slug = 5, 'collapse_remedies'
    title = 'Remedies of the ensemble collapse'
    question = 'Does a larger N, more EnKF inflation or PF state jitter improve calibration without losing skill (vs the default settings)?'
    default_scenarios = ['ic_Ks_upd']

    def variants(self, o):
        sc = self.scenarios(o)
        return [
            C.Variant('baseline', 'default settings', sc, ['enkf', 'pf'], prior_bias='none'),
            C.Variant('N2x', f'N x2 ({2 * o.nens})', sc, ['enkf', 'pf'], nens=2 * o.nens, prior_bias='none'),
            C.Variant('infl13', 'EnKF inflation 1.3', sc, ['enkf'], prior_bias='none', extra='--inflation 1.3'),
            C.Variant('jitter', 'PF state jitter 0.01', sc, ['pf'], prior_bias='none', extra='--pf-jitter-std-state 0.01'),
            C.Variant('infl2', 'EnKF inflation 2.0', sc, ['enkf'], prior_bias='none', extra='--inflation 2.0'),
            C.Variant('jitter03', 'PF state jitter 0.03', sc, ['pf'], prior_bias='none', extra='--pf-jitter-std-state 0.03'),
            C.Variant('jitter10', 'PF state jitter 0.1', sc, ['pf'], prior_bias='none', extra='--pf-jitter-std-state 0.1'),
            C.Variant('loc1', 'EnKF covariance localisation L = 1 m', sc, ['enkf'], prior_bias='none', extra='--loc-length 1.0',
                      note='consistent localised EnKF (ert_localisation.py): Gaspari-Cohn taper on state-obs AND obs-obs covariance (zero beyond 2 L); its inflation is a std factor'),
            C.Variant('loc05', 'EnKF covariance localisation L = 0.5 m', sc, ['enkf'], prior_bias='none', extra='--loc-length 0.5'),
            C.Variant('locPinfl3', 'localised EnKF + parameter inflation x3', sc, ['enkf'], prior_bias='none',
                      extra='--loc-length 1.0 --inflation-params 3.0', note='only meaningful for scenarios that update parameters (ic_Ks_upd, ...)'),
            C.Variant('locPjit2e7', 'localised EnKF + parameter jitter 2e-7 (physical units, ~10 % of Ks)', sc, ['enkf'], prior_bias='none',
                      extra='--loc-length 1.0 --jitter-params 2e-7', note='jitter is in physical units (Ks about 2e-6 m/s); 0.2 destroyed the run'),
            C.Variant('obserr10', 'observation error 10 %', sc, ['enkf', 'pf'], prior_bias='none', extra='--obs-err 10',
                      note='the synthetic noise is 5 %: the filter is told to trust the data less'),
            C.Variant('obserr25', 'observation error 25 %', sc, ['enkf', 'pf'], prior_bias='none', extra='--obs-err 25'),
            C.Variant('resample05', 'PF resample if N_eff < N/2', sc, ['pf'], prior_bias='none',
                      extra='--pf-resample-threshold 0.5', unverified=True,
                      note='todo.md 5.2: weights carried between cycles when not resampling is not verified'),
        ]

    def verdict(self, df, o, rdir):
        items, cands = [], []
        if df.empty or 'baseline' not in set(df['variant']):
            return dict(overall='INCONCLUSIVE: no scored baseline yet', items=[])
        for var in [v for v in dict.fromkeys(df['variant']) if v != 'baseline']:
            for da in sorted(df.loc[df['variant'] == var, 'da'].unique()):
                d = df[(df['da'] == da) & df['variant'].isin(['baseline', var])]
                res = {col: C.compare(d, col, kind, 'variant', 'baseline', var, t,
                                       min_effect=THRESH['min_coverage_effect'] if col == SW + 'coverage' else 0.0)
                       for col, kind, t, _ in H5_METRICS}
                prim, skill = res[SW + 'coverage'][0], res[SW + 'skill_vs_ol'][0]
                n = res[SW + 'coverage'][3]
                parts = []
                for col, _, _, lab in H5_METRICS:
                    m, s, k = raw_diff(d, col, 'variant', 'baseline', var)
                    parts.append(f"{lab.split(' (')[0]} {m:+.3g}" if k else f"{lab.split(' (')[0]} n/a")
                verdict = {'better': 'BETTER', 'worse': 'WORSE'}.get(prim, 'INCONCLUSIVE')
                flag = ' (loses skill)' if skill == 'worse' else ''
                items.append(item(f'{var} ({da})', verdict + flag, f"vs baseline: {', '.join(parts)}; n={n}"))
                if prim == 'better' and skill != 'worse':
                    cands.append(f'{var} ({da})')
        overall = ('candidates: ' + ', '.join(cands)) if cands else 'no variant clearly better than the baseline (on coverage, seed rule)'
        return dict(overall=overall, items=items)

    def table(self, df):
        return C.agg_table(df, ['variant', 'da'], [m[0] for m in H5_METRICS] + [SW + 'crps'])

    def plot(self, df, o, rdir):
        if df.empty:
            return []
        fr = df.assign(group=df['variant'] + ':' + df['da'])
        ms = [dict(col=c, label=lab, target=t) for c, _, t, lab in H5_METRICS]
        return [C.plot_groups(fr, ms, os.path.join(rdir, 'plot_remedies.png'), 'H5 remedies vs baseline (one point per seed, bar = mean)')]


HYPS = {h.id: h for h in (H1(), H2(), H3(), H4(), H5())}
