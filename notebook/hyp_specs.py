# =============================================================================
# Hypotheses of the synthetic ERT twin: question, variants, settings of the generic templates.
# (machinery and templates: da_diagnostics.hypotheses; CATHY adapter: hyp_common.py)
# =============================================================================
#   H1  unbiased prior centred + open loop calibrated        CentredPriorCalibratedOpenLoop
#   H2  EnKF vs PF                                            Pairwise
#   H3  scenario ladder (which parameter group breaks it)     Ladder
#   H4  initial-condition prior: per layer vs one scalar      own verdict (open loop + DA, three variants)
#   H5  remedies of the collapse (N, inflation, PF jitter)    VsBaseline
# Each has run_hyp<N>.py / summarise_hyp<N>.py / plot_hyp<N>.py. To add H6: a class here (a template subclass when one fits),
# register it in HYPS and add the three one-line scripts (copy run_hyp2.py / summarise_hyp2.py / plot_hyp2.py).
#
# THRESH are RULES OF THUMB, not results: change them here. A metric is called BETTER / WORSE only by the seed rule of
# da_diagnostics.compare.decide(); absolute checks (H1) print PASS / FAIL with "(indicative)" when fewer than MIN_SEEDS seeds exist.
# =============================================================================
import os

import numpy as np  # noqa: F401
import pandas as pd  # noqa: F401

import hyp_common as C
from da_diagnostics.hypotheses import CentredPriorCalibratedOpenLoop, Ladder, Pairwise, VsBaseline
from da_diagnostics.hypotheses.base import diff_text, item, raw_diff  # noqa: F401

THRESH = dict(
    prior_tol_sigma=0.2,                 # H1: |offset of the sampled prior mean| in prior sigmas (prior_bias_check --tol)
    # H1 open loop. The twin truth is the CENTRE of the unbiased prior, not a draw from it: the error of the ensemble mean
    # is then only the sampling noise sigma/sqrt(N), so a healthy unbiased open loop has spread/RMSE ~ sqrt(N) (N=16: 4, measured
    # 3.76) and coverage ABOVE its nominal. Too wide is therefore not a failure; too narrow or biased is.
    ol_coverage_tol=0.05,                # coverage may be at most this far below its nominal 0.9 (N-1)/(N+1)
    ol_spread_skill_frac=0.5,            # spread/RMSE must be at least this fraction of sqrt(N)
    min_coverage_effect=0.05,            # H3, H5: a coverage change smaller than this is never called a finding
)
SPREAD_SKILL_TARGET = 1.0                           # coverage target: 0.9 (N-1)/(N+1) per N, column 'cov_target' (coverage_nominal)
SW = 'sw_all_'


# -----------------------------------------------------------------------------
# H1: is the unbiased prior centred, and is the open loop calibrated?
# -----------------------------------------------------------------------------
class H1(CentredPriorCalibratedOpenLoop):
    id, slug = 1, 'prior_centred'
    title = 'Unbiased prior centred, open loop calibrated'
    question = ("With --prior-bias none, is the sampled prior centred on the truth (static check), and does the "
                "open-loop ensemble cover it (coverage at least its nominal 0.9 (N-1)/(N+1), spread/RMSE about sqrt(N))?")
    default_scenarios = ['ic']
    prefix = SW
    prior_tol_sigma = THRESH['prior_tol_sigma']
    ol_coverage_tol = THRESH['ol_coverage_tol']
    ol_spread_skill_frac = THRESH['ol_spread_skill_frac']

    def variants(self, o):
        return [C.Variant('unbiased', 'unbiased prior', self.scenarios(o), ['enkf', 'pf'], prior_bias='none',
                          note='open loop = the calibration test; EnKF and PF runs give the context')]

    def static_commands(self, o, rdir):
        pb, ob = os.path.join(rdir, 'prior_bias.csv'), os.path.join(rdir, 'offset_budget.csv')
        ns = sorted({16, 32, 64, o.nens})
        return [('prior_bias', ['prior_bias_check.py', '--case', o.case, '--csv', pb, '--tol', str(THRESH['prior_tol_sigma'])], pb),
                ('offset_budget', ['mean_offset_budget.py', '--case', o.case, '--n', *map(str, ns), '--n-eff', '12', '2',
                                   '--csv', ob], ob)]


# -----------------------------------------------------------------------------
# H2: EnKF vs PF
# -----------------------------------------------------------------------------
class H2(Pairwise):
    id, slug = 2, 'algo'
    title = 'EnKF vs particle filter'
    question = 'With an unbiased prior, which filter gives the better calibrated and more accurate ensemble (paired by seed)?'
    default_scenarios = ['ic_Ks_upd']
    group_col, base, other, split_col = 'da', 'enkf', 'pf', 'scenario'
    metrics = [  # column, kind, target, label
        (SW + 'crps', 'lower', None, 'CRPS sw (primary)'),
        (SW + 'coverage', 'closer', 'cov_target', '90 % coverage'),
        (SW + 'spread_skill', 'closer', SPREAD_SKILL_TARGET, 'spread / RMSE'),
        (SW + 'skill_vs_ol', 'higher', None, 'skill vs open loop'),
        ('frac_truth_in_90', 'higher', None, 'parameters: truth in 90 % range'),
        ('mean_contraction', 'lower', None, 'parameters: contraction'),
    ]
    table_extra = [SW + 'rmse']
    plot_name = 'plot_algo.png'

    def variants(self, o):
        return [C.Variant('algo', 'EnKF and PF', self.scenarios(o), ['enkf', 'pf'], prior_bias='none')]


H2_METRICS = H2.metrics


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


class H3(Ladder):
    id, slug = 3, 'scenarios'
    title = 'Scenario ladder: which parameter group breaks the calibration'
    question = ('Going ic -> ic_Ks_upd -> ic_VGP_Ks_upd -> full_upd (more parameters updated), at which rung does '
                'calibration clearly get worse (seed rule), for each filter?')
    default_scenarios = LADDER
    level_col, split_col, levels = 'scenario', 'da', LADDER
    metrics = H3_METRICS
    min_effect = THRESH['min_coverage_effect']
    table_extra = ['frac_truth_in_90', 'mean_contraction']
    plot_metrics = H3_METRICS + [('frac_truth_in_90', 'higher', None, 'parameters: truth in 90 % range')]

    def variants(self, o):
        return [C.Variant('ladder', 'scenario ladder', self.scenarios(o), ['enkf', 'pf'], prior_bias='none')]

    def order(self, df, o):
        present = set(df['scenario'])
        return ([s for s in (self.scenarios(o) if o.scenarios else LADDER) if s in present]
                + sorted(present - set(LADDER) - set(o.scenarios or [])))



# -----------------------------------------------------------------------------
# H4: initial-condition prior representation
# -----------------------------------------------------------------------------
H4_OL = [(SW + 'rmse_ol', 'lower', None, 'open-loop RMSE sw'), (SW + 'coverage_ol', 'closer', 'cov_target', 'open-loop coverage')]
H4_DA = [(SW + 'crps', 'lower', None, 'CRPS sw (primary)'), (SW + 'coverage', 'closer', 'cov_target', '90 % coverage'),
         (SW + 'skill_vs_ol', 'higher', None, 'skill vs open loop')]


class H4(C.Hyp):   # own verdict: open-loop rows + DA rows, and a third (spatial) variant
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


class H5(VsBaseline):
    id, slug = 5, 'collapse_remedies'
    title = 'Remedies of the ensemble collapse'
    question = 'Does a larger N, more EnKF inflation or PF state jitter improve calibration without losing skill (vs the default settings)?'
    default_scenarios = ['ic_Ks_upd']
    group_col, baseline, split_col = 'variant', 'baseline', 'da'
    metrics = H5_METRICS
    guard = SW + 'skill_vs_ol'
    min_effect = {SW + 'coverage': THRESH['min_coverage_effect']}
    table_extra = [SW + 'crps']
    plot_name = 'plot_remedies.png'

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


HYPS = {h.id: h for h in (H1(), H2(), H3(), H4(), H5())}
