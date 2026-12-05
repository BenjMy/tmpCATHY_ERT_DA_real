# =============================================================================
# Hypotheses: question, variants, verdict rules, table, figures.   (framework: hyp_common.py)
# =============================================================================
#   H1  unbiased prior centred + open loop calibrated        run_hyp1.py   summarise_hyp1.py   plot_hyp1.py
#   H2  EnKF vs PF                                            run_hyp2.py   summarise_hyp2.py   plot_hyp2.py
#   H5  remedies of the collapse (N, inflation, PF jitter)    run_hyp5.py   summarise_hyp5.py   plot_hyp5.py
# H3 (scenarios), H4 (initial condition), H6.. are not written yet: add a class here, register it in HYPS and add the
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
    ol_coverage_min=0.7,                 # H1: open-loop 90 % coverage at least this (target 0.9)
    ol_spread_skill=(0.5, 2.0),          # H1: open-loop spread / RMSE inside this range (target 1)
)
COVERAGE_TARGET, SPREAD_SKILL_TARGET = 0.9, 1.0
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


def item(name, verdict, detail=''):
    return dict(item=name, verdict=verdict, detail=detail)


# -----------------------------------------------------------------------------
# H1: is the unbiased prior centred, and is the open loop calibrated?
# -----------------------------------------------------------------------------
class H1(C.Hyp):
    id, slug = 1, 'prior_centred'
    title = 'Unbiased prior centred, open loop calibrated'
    question = ("With --prior-bias none, is the sampled prior centred on the truth (static check), and does the "
                "open-loop ensemble cover the truth (coverage near 0.9, spread/RMSE near 1)?")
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
        lo, hi = THRESH['ol_spread_skill']
        ok = cov >= THRESH['ol_coverage_min'] and lo <= ss <= hi
        why = []
        if cov < THRESH['ol_coverage_min']:
            why.append(f"coverage {cov:.3f} < {THRESH['ol_coverage_min']} (ensemble too narrow)")
        if ss < lo:
            why.append(f"spread/RMSE {ss:.3f} < {lo} (too narrow)")
        if ss > hi:
            why.append(f"spread/RMSE {ss:.3f} > {hi} (too wide)")
        note = '' if n >= C.MIN_SEEDS else f" (indicative: {n} < {C.MIN_SEEDS} seeds)"
        return item('open-loop calibration', ('PASS' if ok else 'FAIL') + note,
                    f"coverage {cov:.3f} (target 0.9), spread/RMSE {ss:.3f} (target 1), n seeds {n}" + ('' if ok else '; ' + '; '.join(why)))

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
            out.append(C.plot_groups(ol, [dict(col=SW + 'coverage_ol', label='open-loop 90 % coverage', target=COVERAGE_TARGET),
                                          dict(col=SW + 'spread_skill_ol', label='open-loop spread / RMSE', target=SPREAD_SKILL_TARGET),
                                          dict(col=SW + 'rmse_ol', label='open-loop RMSE sw', target=None)],
                                     os.path.join(rdir, 'plot_open_loop_calibration.png'), 'H1 open loop, unbiased prior'))
            out.append(C.plot_groups(df.assign(group=df['da']), [dict(col=SW + 'coverage', label='DA 90 % coverage', target=COVERAGE_TARGET),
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
    (SW + 'coverage', 'closer', COVERAGE_TARGET, '90 % coverage'),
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
                items.append(item(f'{sc}: {label}', win, f"(pf - enkf = {m:+.3g} +- {s:.2g}, n={n})"))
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
# H5: remedies of the collapse
# -----------------------------------------------------------------------------
H5_METRICS = [
    (SW + 'coverage', 'closer', COVERAGE_TARGET, '90 % coverage (primary)'),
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
                res = {col: C.compare(d, col, kind, 'variant', 'baseline', var, t) for col, kind, t, _ in H5_METRICS}
                prim, skill = res[SW + 'coverage'][0], res[SW + 'skill_vs_ol'][0]
                n = res[SW + 'coverage'][3]
                parts = []
                for col, _, _, lab in H5_METRICS:
                    m, s, _ = raw_diff(d, col, 'variant', 'baseline', var)
                    parts.append(f"{lab.split(' (')[0]} {m:+.3g}")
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


HYPS = {h.id: h for h in (H1(), H2(), H5())}
