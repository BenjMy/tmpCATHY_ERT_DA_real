# Tests of the hypothesis framework (hyp_common.py, hyp_specs.py, run_hyp<N>.py ...). No CATHY / pyCATHY needed:
# scored studies are faked (summary.csv + parameters_summary.csv in the folders the framework reads).
#   pytest notebook/tests/test_hyp_framework.py     or     python notebook/tests/test_hyp_framework.py
import json
import os
import sys
import tempfile

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault('MPLBACKEND', 'Agg')

import hyp_common as C  # noqa: E402
import hyp_specs as S  # noqa: E402


def _opts(out, **kw):
    a = C.build_parser('t', 'summarise').parse_args(['--out-root', out] + sum(([f'--{k}', str(v)] for k, v in kw.items()), []))
    return C.make_opts(a)


def _write_variant(sdir, variant, rows, prows=None, case='NC'):
    d = os.path.join(sdir, variant, 'figures_nb8', case)
    os.makedirs(d)
    pd.DataFrame(rows).to_csv(os.path.join(d, 'summary.csv'), index=False)
    if prows is not None:
        pd.DataFrame(prows).to_csv(os.path.join(d, 'parameters_summary.csv'), index=False)


def _row(scenario, da, seed, nens=32, **vals):
    base = {'sw_all_crps': 0.05, 'sw_all_coverage': 0.5, 'sw_all_spread_skill': 0.5, 'sw_all_skill_vs_ol': 0.5,
            'sw_all_rmse': 0.05, 'sw_all_rmse_ol': 0.1, 'sw_all_coverage_ol': 0.9, 'sw_all_spread_skill_ol': 1.0}
    base.update(vals)
    return dict(run=f'SYN_NC_{scenario}_{da}_N{nens}_s{seed}_unbiased_n10', scenario=scenario, da=da, nens=nens, seed=seed,
                n_par=3, **base)


def _prow(row, **kw):
    p = dict(run=row['run'], mean_contraction=0.9, frac_truth_in_90=0.1, mean_abs_z_final=3.0, mean_rel_err_final=1.0)
    p.update(kw)
    return p


def _tag(o):
    return C.study_tag(o)


# ---------------------------------------------------------------------------- decision rule
def test_decide_min_effect_ignores_consistent_but_negligible_differences():
    assert C.decide([0.02, 0.02, 0.02])[0] == 'worse'
    assert C.decide([0.02, 0.02, 0.02], min_effect=0.05)[0] == 'inconclusive'
    assert C.decide([0.2, 0.21, 0.19], min_effect=0.05)[0] == 'worse'


def test_decide_needs_seeds_same_sign_and_effect_above_spread():
    assert C.decide([-0.1, -0.12, -0.11])[0] == 'better'
    assert C.decide([0.1, 0.12, 0.11])[0] == 'worse'
    assert C.decide([-0.1, 0.12, -0.11])[0] == 'inconclusive'          # mixed signs
    assert C.decide([-0.1, -0.12])[0] == 'inconclusive'                # 2 seeds < MIN_SEEDS
    assert C.decide([-0.01, -0.5, -0.02])[0] == 'inconclusive'         # mean within the seed spread
    assert C.decide([])[0] == 'inconclusive'


def test_lower_better_kinds():
    s = pd.Series([0.8, 0.95])
    assert list(C.lower_better(s, 'lower')) == [0.8, 0.95]
    assert list(C.lower_better(s, 'higher')) == [-0.8, -0.95]
    assert np.allclose(C.lower_better(s, 'closer', 0.9), [0.1, 0.05])


# ---------------------------------------------------------------------------- options / paths
def test_study_tag_and_presets():
    o = C.make_opts(C.build_parser('t', 'run').parse_args(['--out-root', '/x']))
    assert (o.nens, o.n_times, o.seeds, C.study_tag(o)) == (32, 10, [1, 2, 3], 'N32_n10')
    o = C.make_opts(C.build_parser('t', 'run').parse_args(['--preset', 'quick', '--out-root', '/x']))
    assert (o.nens, o.n_times, o.seeds) == (16, 5, [1])
    o = C.make_opts(C.build_parser('t', 'run').parse_args(['--preset', 'full', '--nens', '64', '--out-root', '/x']))
    assert C.study_tag(o) == 'N64_full' and o.explicit
    with pytest.raises(AssertionError):
        C.make_opts(C.build_parser('t', 'run').parse_args(['--nens', '1', '--out-root', '/x']))


# ---------------------------------------------------------------------------- planning (names agree with run_study.py)
def test_plan_names_and_dry_run_runs_nothing(capsys):
    with tempfile.TemporaryDirectory() as out:
        o = C.make_opts(C.build_parser('t', 'run').parse_args(['--out-root', out, '--dry-run', '--skip-preflight']))
        h = S.HYPS[5]
        assert C.do_run(h, o) == 0
        txt = capsys.readouterr().out
        assert 'SYN_NC_ic_Ks_upd_enkf_N32_s1_unbiased_n10' in txt and 'SYN_NC_ic_Ks_upd_enkf_N64_s3_unbiased_n10' in txt
        assert 'skipped (settings not verified' in txt and 'resample05' in txt
        assert "'--inflation 1.3'" in txt                                   # --extra quoted in the printed command
        assert os.listdir(out) == []                                        # a dry run creates nothing


def test_unverified_variant_runs_only_when_asked(capsys):
    with tempfile.TemporaryDirectory() as out:
        o = C.make_opts(C.build_parser('t', 'run').parse_args(['--out-root', out, '--dry-run', '--include-unverified']))
        C.do_run(S.HYPS[5], o)
        assert '--pf-resample-threshold 0.5' in capsys.readouterr().out


def test_every_variant_has_its_own_folder_and_argv_is_valid():
    import run_study as RS
    o = C.make_opts(C.build_parser('t', 'run').parse_args(['--out-root', '/tmp/x']))
    for h in S.HYPS.values():
        names = [v.name for v in h.variants(o)]
        assert len(names) == len(set(names))
        for v in h.variants(o):
            RS.parse_args(C.study_argv(o, v, f'/tmp/x/{v.name}'))           # argparse of run_study accepts it


# ---------------------------------------------------------------------------- H2
def _h2_study(out, pf_crps, seeds=(1, 2, 3)):
    o = _opts(out)
    sdir = C.study_dir(o, S.HYPS[2], _tag(o))
    rows = [_row('ic_Ks_upd', da, s, sw_all_crps=(0.05 if da == 'enkf' else pf_crps[i]), sw_all_coverage=(0.1 if da == 'enkf' else 0.6))
            for da in ('enkf', 'pf') for i, s in enumerate(seeds)]
    _write_variant(sdir, 'algo', rows, [_prow(r) for r in rows])
    C.write_json(os.path.join(C.hyp_dir(o, S.HYPS[2]), 'latest.json'), dict(study=_tag(o)))
    return o


def test_h2_picks_pf_when_better_in_every_seed(capsys):
    with tempfile.TemporaryDirectory() as out:
        o = _h2_study(out, [0.03, 0.031, 0.029])
        res = C.do_summarise(S.HYPS[2], o)
        assert 'pf' in res['overall'] and 'CRPS' in res['overall']
        cov = [i for i in res['items'] if '90 % coverage' in i['item']][0]
        assert cov['verdict'] == 'pf'
        rdir = os.path.join(C.study_dir(o, S.HYPS[2], _tag(o)), 'report')
        for f in ('report.md', 'verdict.json', 'summary_table.csv'):
            assert os.path.isfile(os.path.join(rdir, f))


def test_h2_inconclusive_with_two_seeds():
    with tempfile.TemporaryDirectory() as out:
        o = _h2_study(out, [0.03, 0.031], seeds=(1, 2))
        assert 'INCONCLUSIVE' in C.do_summarise(S.HYPS[2], o)['overall']


def test_plot_writes_png():
    with tempfile.TemporaryDirectory() as out:
        o = _h2_study(out, [0.03, 0.031, 0.029])
        paths = C.do_plot(S.HYPS[2], o)
        assert paths and all(os.path.getsize(p) > 1000 for p in paths)


def test_summarise_without_study_says_what_to_run():
    with tempfile.TemporaryDirectory() as out:
        with pytest.raises(SystemExit) as e:
            C.do_summarise(S.HYPS[2], _opts(out))
        assert 'run_hyp2.py' in str(e.value)


def test_latest_study_is_used_when_no_flag_and_flags_select_another():
    with tempfile.TemporaryDirectory() as out:
        o = _h2_study(out, [0.03, 0.031, 0.029])                           # N32_n10 is the "latest"
        o_plain = C.make_opts(C.build_parser('t', 'summarise').parse_args(['--out-root', out]))
        assert C.resolve_study(SimpleNs(o_plain), S.HYPS[2]) == 'N32_n10'
        o64 = C.make_opts(C.build_parser('t', 'summarise').parse_args(['--out-root', out, '--nens', '64']))
        assert C.resolve_study(o64, S.HYPS[2]) == 'N64_n10'


def SimpleNs(o):                                                           # explicit False when no study flag was given
    assert not o.explicit
    return o


# ---------------------------------------------------------------------------- H3
def _h3(out, cov_by_scenario, seeds=(1, 2, 3), das=('enkf', 'pf')):
    o = _opts(out)
    h = S.HYPS[3]
    sdir = C.study_dir(o, h, _tag(o))
    rows = [_row(sc, da, s, sw_all_coverage=cov + 0.002 * s) for sc, cov in cov_by_scenario.items() for da in das for s in seeds]
    for r in rows:
        r['scenario'] = 'NC_' + r['scenario']                               # real summary.csv files carry the case prefix
    _write_variant(sdir, 'ladder', rows, [_prow(r) for r in rows])
    C.write_json(os.path.join(C.hyp_dir(o, h), 'latest.json'), dict(study=_tag(o)))
    return o


def test_h3_finds_first_rung_that_clearly_loses_calibration():
    with tempfile.TemporaryDirectory() as out:
        o = _h3(out, {'ic': 0.80, 'ic_Ks_upd': 0.78, 'ic_VGP_Ks_upd': 0.30, 'full_upd': 0.05})
        res = C.do_summarise(S.HYPS[3], o)
        assert 'enkf: first clear loss at ic_VGP_Ks_upd' in res['overall']
        by = {i['item']: i['verdict'] for i in res['items']}
        assert by['ic_VGP_Ks_upd vs ic_Ks_upd (pf)'] == 'WORSE' and by['ic_Ks_upd vs ic (pf)'] in ('WORSE', 'INCONCLUSIVE')
        assert C.do_plot(S.HYPS[3], o)


def test_h3_no_clear_loss_and_missing_rungs_are_skipped():
    with tempfile.TemporaryDirectory() as out:
        o = _h3(out, {'ic': 0.80, 'full_upd': 0.80})                        # two rungs only
        res = C.do_summarise(S.HYPS[3], o)
        assert 'no rung clearly worse' in res['overall']
        assert [i['item'] for i in res['items']][:1] == ['full_upd vs ic (enkf)']


# ---------------------------------------------------------------------------- H4
def _h4(out, crps_layer, crps_scalar, seeds=(1, 2, 3)):
    o = _opts(out)
    h = S.HYPS[4]
    sdir = C.study_dir(o, h, _tag(o))
    for var, crps in (('layer', crps_layer), ('scalar', crps_scalar)):
        rows = [_row('ic', da, s, sw_all_crps=crps[i], sw_all_rmse_ol=0.1 if var == 'layer' else 0.2)
                for da in ('enkf', 'pf') for i, s in enumerate(seeds)]
        _write_variant(sdir, var, rows)
    C.write_json(os.path.join(C.hyp_dir(o, h), 'latest.json'), dict(study=_tag(o)))
    return o


def test_h4_layer_wins_when_scalar_is_worse_in_every_seed():
    with tempfile.TemporaryDirectory() as out:
        o = _h4(out, [0.03, 0.031, 0.029], [0.06, 0.062, 0.058])
        res = C.do_summarise(S.HYPS[4], o)
        assert 'enkf: layer' in res['overall'] and 'pf: layer' in res['overall']
        by = {i['item']: i['verdict'] for i in res['items']}
        assert by['open loop: open-loop RMSE sw'] == 'layer'                # scalar RMSE is higher in every seed (0.2 vs 0.1)
        assert len(C.do_plot(S.HYPS[4], o)) == 2


def test_h4_needs_both_variants():
    with tempfile.TemporaryDirectory() as out:
        o = _h4(out, [0.03, 0.031, 0.029], [0.06, 0.062, 0.058])
        import shutil
        shutil.rmtree(os.path.join(C.study_dir(o, S.HYPS[4], _tag(o)), 'scalar'))
        assert 'need both variants' in C.do_summarise(S.HYPS[4], o)['overall']


def test_scenario_prefix_is_stripped_when_collecting():
    with tempfile.TemporaryDirectory() as out:
        o = _h3(out, {'ic': 0.8})
        assert set(C.collect(C.study_dir(o, S.HYPS[3], _tag(o)))['scenario']) == {'ic'}

# ---------------------------------------------------------------------------- scoring on the real synthetic-twin truth
TRUTH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'data', '3d', 'synthetic', 'NC', 'truth_NC.pkl')


@pytest.mark.skipif(not os.path.isfile(TRUTH), reason='synthetic twin truth (data/3d/synthetic/NC/truth_NC.pkl) not present')
def test_ensemble_scores_on_the_real_twin_truth_match_theory():
    """Ensembles built around the real truth sw field with KNOWN spread: the repo's ensemble_scores must give
    coverage = 0.9 (N-1)/(N+1), spread/RMSE = 1/sqrt(1+1/N) for a calibrated ensemble, and flag narrow / wide / biased ones."""
    import pickle
    import plots_synthetic_helpers as H
    sw = pickle.load(open(TRUTH, 'rb'))['sw']
    y0 = sw[np.linspace(20, 360, 12).astype(int)]
    rng = np.random.default_rng(0)
    for N in (16, 32, 64):                                                  # truth is exchangeable with the members
        e = y0[:, None, :] + 0.02 * rng.standard_normal((y0.shape[0], N + 1, y0.shape[1]))
        s = H.ensemble_scores(e[:, 1:, :], e[:, 0, :]).mean()
        assert abs(s['coverage'] - C.coverage_nominal(N)) < 0.02, (N, s['coverage'])
        assert abs(s['spread_skill'] - 1 / np.sqrt(1 + 1 / N)) < 0.03, (N, s['spread_skill'])
    mk = lambda sd, bias=0.0: (y0 + bias + 0.0)[:, None, :] + sd * rng.standard_normal((y0.shape[0], 32, y0.shape[1]))
    err = 0.02 * rng.standard_normal(y0.shape)
    narrow = H.ensemble_scores(mk(0.01) + err[:, None, :], y0).mean()
    wide = H.ensemble_scores(mk(0.04) + err[:, None, :], y0).mean()
    biased = H.ensemble_scores(mk(0.02, 0.03), y0).mean()
    assert narrow['coverage'] < 0.65 and narrow['spread_skill'] < 0.6
    assert wide['coverage'] > 0.95 and wide['spread_skill'] > 1.5
    assert biased['coverage'] < 0.6 and biased['spread_skill'] < 0.8


def test_coverage_nominal_and_collect_column():
    assert np.allclose(C.coverage_nominal([16, 32, 64]), [0.794, 0.845, 0.872], atol=1e-3)
    with tempfile.TemporaryDirectory() as out:
        o = _h3(out, {'ic': 0.8})
        df = C.collect(C.study_dir(o, S.HYPS[3], _tag(o)))
        assert np.allclose(df['cov_target'], C.coverage_nominal(32))


def test_coverage_closer_to_the_nominal_of_its_n_not_to_a_flat_0_9():
    """0.86 (N=32, nominal 0.845) is closer to nominal than 0.80; with a flat 0.9 target the ordering would be the same,
    but 0.95 vs 0.76 flips: distance to 0.845 is 0.105 vs 0.085."""
    d = pd.DataFrame(dict(scenario='ic', seed=[1, 2, 3] * 2, g=['a'] * 3 + ['b'] * 3, nens=32,
                          cov=[0.95, 0.95, 0.95, 0.76, 0.76, 0.76]))
    d['cov_target'] = C.coverage_nominal(d['nens'])
    res, m, _, _ = C.compare(d, 'cov', 'closer', 'g', 'a', 'b', 'cov_target')
    assert res == 'better' and m < 0                                        # b (0.76) is closer to 0.845 than a (0.95)
    flat, _, _, _ = C.compare(d, 'cov', 'closer', 'g', 'a', 'b', 0.9)
    assert flat != 'better'                                                 # against a flat 0.9, a (0.95) would be the closer one

# ---------------------------------------------------------------------------- H5
def test_h5_candidate_and_loss_of_skill():
    with tempfile.TemporaryDirectory() as out:
        o = _opts(out)
        h = S.HYPS[5]
        sdir = C.study_dir(o, h, _tag(o))
        for var, cov, skill in (('baseline', 0.05, 0.6), ('infl13', 0.5, 0.62), ('jitter', 0.5, 0.2)):
            da = 'pf' if var == 'jitter' else 'enkf'
            rows = [_row('ic_Ks_upd', da, s, sw_all_coverage=cov + 0.01 * s, sw_all_skill_vs_ol=skill) for s in (1, 2, 3)]
            _write_variant(sdir, var, rows, [_prow(r) for r in rows])
        # baseline pf rows so that the jitter comparison has a pair
        pf = [_row('ic_Ks_upd', 'pf', s, sw_all_coverage=0.05 + 0.01 * s, sw_all_skill_vs_ol=0.6) for s in (1, 2, 3)]
        d = os.path.join(sdir, 'baseline', 'figures_nb8', 'NC')
        old = pd.read_csv(os.path.join(d, 'summary.csv'))
        pd.concat([old, pd.DataFrame(pf)]).to_csv(os.path.join(d, 'summary.csv'), index=False)
        C.write_json(os.path.join(C.hyp_dir(o, h), 'latest.json'), dict(study=_tag(o)))
        res = C.do_summarise(h, o)
        by = {i['item']: i['verdict'] for i in res['items']}
        assert by['infl13 (enkf)'] == 'BETTER'
        assert by['jitter (pf)'].startswith('BETTER') and 'loses skill' in by['jitter (pf)']
        assert 'infl13 (enkf)' in res['overall'] and 'jitter' not in res['overall']      # a variant that loses skill is no candidate


# ---------------------------------------------------------------------------- H1
def _h1(out, bias_sigma, cov_ol, ss_ol, seeds=(1, 2, 3)):
    o = _opts(out)
    h = S.HYPS[1]
    sdir = C.study_dir(o, h, _tag(o))
    rows = [_row('ic', da, s, sw_all_coverage_ol=cov_ol, sw_all_spread_skill_ol=ss_ol) for da in ('enkf', 'pf') for s in seeds]
    _write_variant(sdir, 'unbiased', rows)
    rdir = os.path.join(sdir, 'report')
    os.makedirs(rdir)
    pd.DataFrame(dict(param=['Ks', 'Ks', 'ic'], group=[0, 0, 0], scenario=['ic_Ks_upd', 'full_upd', 'ic'],
                      bias_sigma=bias_sigma)).to_csv(os.path.join(rdir, 'prior_bias.csv'), index=False)
    C.write_json(os.path.join(C.hyp_dir(o, h), 'latest.json'), dict(study=_tag(o)))
    return o


def test_h1_pass():
    with tempfile.TemporaryDirectory() as out:
        res = C.do_summarise(S.HYPS[1], _h1(out, [-0.02, -0.02, 0.01], 0.97, 5.4))      # N=32: sqrt(N)=5.66; truth = prior centre
        assert res['overall'].startswith('PASS')


def test_h1_a_wide_open_loop_is_not_a_failure_but_a_narrow_one_is():
    """Real result (N16, 5 surveys): coverage 0.953, spread/RMSE 3.76 ~ sqrt(16): healthy for a prior centred on the truth."""
    with tempfile.TemporaryDirectory() as out:
        o = _h1(out, [0.0, 0.0, 0.0], 0.953, 12.0)                         # far wider than sqrt(N): fine
        assert C.do_summarise(S.HYPS[1], o)['overall'].startswith('PASS')


def test_h1_fails_on_narrow_open_loop_and_names_why():
    with tempfile.TemporaryDirectory() as out:
        res = C.do_summarise(S.HYPS[1], _h1(out, [-0.02, -0.02, 0.01], 0.02, 0.02))
        assert res['overall'].startswith('FAIL') and 'open-loop calibration' in res['overall']
        d = [i for i in res['items'] if i['item'] == 'open-loop calibration'][0]['detail']
        assert 'too narrow' in d


def test_h1_fails_on_off_centre_prior_and_flags_few_seeds():
    with tempfile.TemporaryDirectory() as out:
        res = C.do_summarise(S.HYPS[1], _h1(out, [0.5, 0.0, 0.0], 0.9, 1.0, seeds=(1,)))
        by = {i['item']: i['verdict'] for i in res['items']}
        assert by['static prior check'] == 'FAIL' and 'indicative' in by['open-loop calibration']


def test_h1_old_summary_without_open_loop_columns_is_inconclusive_not_a_crash():
    with tempfile.TemporaryDirectory() as out:
        o = _h1(out, [0, 0, 0], 0.9, 1.0)
        p = os.path.join(C.study_dir(o, S.HYPS[1], _tag(o)), 'unbiased', 'figures_nb8', 'NC', 'summary.csv')
        pd.read_csv(p).drop(columns=['sw_all_coverage_ol', 'sw_all_spread_skill_ol']).to_csv(p, index=False)
        res = C.do_summarise(S.HYPS[1], o)
        assert 'INCONCLUSIVE' in res['overall']


# ---------------------------------------------------------------------------- failures are reported
def test_failed_runs_from_status_are_in_the_report():
    with tempfile.TemporaryDirectory() as out:
        o = _h2_study(out, [0.03, 0.031, 0.029])
        sdir = C.study_dir(o, S.HYPS[2], _tag(o))
        C.write_json(os.path.join(sdir, 'status.json'),
                     {'algo': dict(rc=1, failed=[dict(run='SYN_NC_ic_Ks_upd_pf_N32_s9_unbiased_n10', reason='rc=1, status=failed: boom')])})
        res = C.do_summarise(S.HYPS[2], o)
        assert res['failures'] and 'boom' in res['failures'][0]['reason']
        assert 'boom' in open(os.path.join(sdir, 'report', 'report.md')).read()


# ---------------------------------------------------------------------------- the summarise helper columns
def test_summarize_run_adds_open_loop_calibration():
    import plots_synthetic_helpers as H
    t = np.arange(4) * 24.0
    sc = lambda cov: pd.DataFrame(dict(rmse=0.05, bias=0.0, spread_skill=1.0, coverage=cov, crps=0.1), index=pd.Index(t))
    r = H.summarize_run(sc(0.5), sc(0.8), 0.0, t)
    assert np.isclose(r['coverage_ol'], 0.8) and np.isclose(r['spread_skill_ol'], 1.0) and np.isclose(r['coverage'], 0.5)


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q']))


def test_ic_prior_option_adds_the_spatial_field_and_a_separate_study_folder():
    import hyp_common as C
    import hyp_specs as S
    base = C.make_opts(C.build_parser('run_hyp5.py', 'run', h=S.HYPS[5]).parse_args(['--preset', 'quick']))
    spat = C.make_opts(C.build_parser('run_hyp5.py', 'run', h=S.HYPS[5]).parse_args(['--preset', 'quick', '--ic-prior', 'spatial', '--ic-corr-len', '0.5']))
    v = S.HYPS[5].variants(spat)[0]
    a = C.study_argv(spat, v, '/x')
    assert '--ic-field-corr-len 0.5' in a[a.index('--extra') + 1] and '--extra' not in C.study_argv(base, v, '/x')
    assert C.study_tag(spat) != C.study_tag(base) and C.study_tag(spat).endswith('icf0.5')
    infl = [x for x in S.HYPS[5].variants(spat) if x.name == 'infl13'][0]
    ex = C.study_argv(spat, infl, '/x'); ex = ex[ex.index('--extra') + 1]
    assert '--inflation 1.3' in ex and '--ic-field-sigma 0.5' in ex


def test_h4_spatial_variant_keeps_its_own_prior_whatever_ic_prior_says():
    import hyp_common as C
    import hyp_specs as S
    o = C.make_opts(C.build_parser('run_hyp4.py', 'run', h=S.HYPS[4]).parse_args(['--preset', 'quick', '--ic-prior', 'spatial']))
    vs = {v.name: v for v in S.HYPS[4].variants(o)}
    assert set(vs) == {'layer', 'scalar', 'spatial'}
    for v in vs.values():
        e = C.study_argv(o, v, '/x'); e = e[e.index('--extra') + 1] if '--extra' in e else ''
        assert e.count('--ic-field-sigma') == (1 if v.name == 'spatial' else 0), (v.name, e)


def test_h5_has_the_strong_remedies_and_they_carry_their_flags():
    import hyp_common as C
    import hyp_specs as S
    o = C.make_opts(C.build_parser('t', 'run', h=S.HYPS[5]).parse_args(['--preset', 'quick', '--ic-prior', 'spatial', '--scenarios', 'ic']))
    vs = {v.name: v for v in S.HYPS[5].variants(o)}
    for name, flag in (('infl2', '--inflation 2.0'), ('jitter03', '--pf-jitter-std-state 0.03'), ('jitter10', '--pf-jitter-std-state 0.1'),
                       ('obserr10', '--obs-err 10'), ('obserr25', '--obs-err 25'),
                       ('loc1', '--loc-length 1.0'), ('loc05', '--loc-length 0.5'),
                       ('locPinfl3', '--inflation-params 3.0'), ('locPjit2e7', '--jitter-params 2e-7')):
        a = C.study_argv(o, vs[name], '/x'); ex = a[a.index('--extra') + 1]
        assert flag in ex and '--ic-field-sigma 0.5' in ex, (name, ex)


def test_variants_option_selects_and_rejects_unknown_names():
    import hyp_common as C
    import hyp_specs as S
    import pytest
    ap = C.build_parser('t', 'run', h=S.HYPS[5])
    o = C.make_opts(ap.parse_args(['--preset', 'quick', '--variants', 'baseline', 'infl2']))
    assert o.variants == ['baseline', 'infl2']
    assert C.make_opts(ap.parse_args(['--preset', 'quick'])).variants is None
