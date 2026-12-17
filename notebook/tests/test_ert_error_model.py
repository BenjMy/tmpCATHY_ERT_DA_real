# Tests of ert_error_model.py (reciprocal error model, filter chain, time correlation), of the keep_keys
# option of ert_data.filter_tldat and of the scenario generator make_scenario_nc_VGP.py. numpy/pandas only.
#   cd notebook && python -m pytest tests/test_ert_error_model.py
import os
import tomllib

import numpy as np
import pandas as pd
import pytest

import ert_data as D
import ert_error_model as M
import make_scenario_nc_VGP as G

NB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_NC = os.path.join(NB, '..', 'data', '3d', 'st5NC')

COLS = ['', 'El-array', 'xA (m)', 'xB (m)', 'xM (m)', 'xN (m)', 'Rho (Ohm.m)', 'Dev. Rho (%)', 'SP (mV)',
        'VMN (mV)', 'IAB (mA)', 'Time (ms)', 'Coef. k (m)', 'Stack', 'Rab (kOhm)', 'Name', 'Date']


def _quads(nel=24):
    """Dipole-dipole quadrupoles on nel electrodes (normal only)."""
    out = []
    for a in range(1, nel - 2):
        b = a + 1
        for m in range(b + 1, nel):
            out.append((a, b, m, m + 1))
    return [q for q in out if q[3] <= nel]


def write_survey(path, rng, a=0.002, b=0.01, dead=(), bad_rows=0, i_ma=100.0):
    """Synthetic Syscal export: every quadrupole measured normal + reciprocal, R = 1..50 ohm, reciprocal
    noise sd = a + b|R|. Electrodes in ``dead``: zero current when they inject."""
    rows = []
    for (qa, qb, qm, qn) in _quads():
        R = float(np.exp(rng.uniform(0, np.log(50))))
        for (A, B, Mm, N) in ((qa, qb, qm, qn), (qm, qn, qa, qb)):
            r = R + rng.normal(0, a + b * R)
            I = 0.0 if (A in dead or B in dead) else i_ma
            rows.append(['', 'x', A, B, Mm, N, r * 10, 0.05, 0, r * I, I, 250, 10.0, 3, 0.3, 'f', 'd'])
    df = pd.DataFrame(rows, columns=COLS)
    if bad_rows:
        df.loc[:bad_rows - 1, 'Dev. Rho (%)'] = 20.0
    df.to_csv(path, index=False, encoding='latin1')
    return df


def test_quad_key_orientation_free():
    k = M.quad_key(1, 6, 11, 16)
    assert k == M.quad_key(11, 16, 1, 6) == M.quad_key(6, 1, 16, 11) == (1, 6, 11, 16)
    assert M.quad_key(1, 6, 11, 16) != M.quad_key(1, 6, 11, 17)


def test_pairing_signs_and_missing_reciprocal(tmp_path):
    p = tmp_path / 's.csv'
    rows = [['', 'x', 1, 2, 3, 4, 0, 0.1, 0, 10.0, 10.0, 250, 1, 3, 0, 'f', 'd'],    # normal R = +1
            ['', 'x', 3, 4, 1, 2, 0, 0.1, 0, 10.2, 10.0, 250, 1, 3, 0, 'f', 'd'],    # reciprocal R = 1.02
            ['', 'x', 2, 1, 4, 3, 0, 0.1, 0, 5.0, 10.0, 250, 1, 3, 0, 'f', 'd'],     # double swap: same quad
            ['', 'x', 1, 2, 5, 6, 0, 0.1, 0, -3.0, 10.0, 250, 1, 3, 0, 'f', 'd'],    # no reciprocal
            ['', 'x', 1, 2, 7, 8, 0, 0.1, 0, 2.0, 10.0, 250, 1, 3, 0, 'f', 'd'],     # reciprocal with
            ['', 'x', 8, 7, 1, 2, 0, 0.1, 0, 2.0, 10.0, 250, 1, 3, 0, 'f', 'd']]     # one swap -> sign flip
    pd.DataFrame(rows, columns=COLS).to_csv(p, index=False)
    pr = M.pair_reciprocals(M.read_raw_survey(p))
    q = pr.loc[[(1, 2, 3, 4)]].iloc[0]
    assert q.has_rec and q.sign_ok
    assert q.Rn == pytest.approx(1.0) and q.Rr == pytest.approx(1.02)
    assert q.e == pytest.approx(-0.02 / 1.01)
    assert not pr.loc[[(1, 2, 5, 6)]].iloc[0].has_rec
    flip = pr.loc[[(1, 2, 7, 8)]].iloc[0]
    assert flip.has_rec and not flip.sign_ok


def test_fit_recovers_error_model(tmp_path):
    rng = np.random.default_rng(1)
    rows = []
    for _ in range(20):                          # 20 surveys' worth of pairs in one table
        write_survey(tmp_path / 's.csv', rng, a=0.0, b=0.02)
        rows.append(M.pair_reciprocals(M.read_raw_survey(tmp_path / 's.csv')))
    pr = pd.concat(rows, ignore_index=True)
    a, b = M.fit_error_model(pr)
    # |R_n - R_r| has sd sqrt(2) * sigma: the 68 % envelope of |dR| ~ 1.4 x b|R| (half-normal 68 % ~ 1 sd)
    assert a >= 0
    assert 0.02 < b < 0.04


def test_flag_chain_and_bad_electrodes(tmp_path):
    rng = np.random.default_rng(2)
    for s in (1, 2, 3):
        write_survey(tmp_path / f'st5t{s:02d}.csv', rng, dead=(7,) if s == 2 else (), bad_rows=4)
    cfg = M.FilterConfig(k_max_m=None, recip_max=0.5)
    em = M.build_error_model(str(tmp_path), [1, 2, 3], cfg=cfg, model_pct=5.0)
    assert 7 in em.bad_electrodes
    assert all(7 not in k for keys in em.keep_keys.values() for k in keys)
    r = em.report
    assert (r['n_stacking'] >= 2).all()          # the 4 rows with dev 20 % (normal and/or reciprocal)
    assert r.loc[2, 'n_current'] > 0
    # common set: the same keys in every survey here
    assert em.keep_keys[1] == em.keep_keys[3]
    # DA error >= model term, and >= the measurement part
    assert (r['err_pct'] >= 5.0).all() and (r['err_pct'] >= r['err_meas_pct']).all()


def test_time_inflation():
    C = pd.DataFrame(np.eye(3), index=[1, 2, 3], columns=[1, 2, 3])
    assert M.time_inflation(C).tolist() == [1.0, 1.0, 1.0]
    C1 = pd.DataFrame(np.ones((3, 3)), index=[1, 2, 3], columns=[1, 2, 3])
    assert M.time_inflation(C1).tolist() == [3.0, 3.0, 3.0]
    Cn = pd.DataFrame([[1, -0.5, np.nan], [-0.5, 1, 0.2], [np.nan, 0.2, 1]], index=[1, 2, 3], columns=[1, 2, 3])
    assert M.time_inflation(Cn).tolist() == pytest.approx([1.0, 1.2, 1.2])


def test_persistent_errors_give_inflation(tmp_path):
    """A quadrupole-specific bias that persists over the surveys must show up as time correlation."""
    rng = np.random.default_rng(3)
    base = write_survey(tmp_path / 'st5t01.csv', rng, b=0.0, a=0.0)
    bias = rng.normal(0, 0.02, len(base) // 2)
    for s in (1, 2, 3, 4):
        df = base.copy()
        R = df['VMN (mV)'] / df['IAB (mA)']
        rec = np.arange(len(df)) % 2 == 1                     # reciprocal rows carry the persistent bias
        R = R * (1 + np.where(rec, np.repeat(bias, 2), 0) + rng.normal(0, 0.002, len(df)))
        df['VMN (mV)'] = R * df['IAB (mA)']
        df.to_csv(tmp_path / f'st5t{s:02d}.csv', index=False)
    em = M.build_error_model(str(tmp_path), [1, 2, 3, 4], cfg=M.FilterConfig(k_max_m=None, common_frac=0.0))
    assert (em.report['inflation'] > 3.0).all()
    em0 = M.build_error_model(str(tmp_path), [1, 2, 3, 4], cfg=M.FilterConfig(k_max_m=None), time_corr=False)
    assert (em0.report['inflation'] == 1.0).all()
    assert (em.report['err_pct'] > em0.report['err_pct']).all()


def _tldat(path, quads):
    el = '\n'.join(f'{i} 0 0' for i in range(12))
    rows = '\n'.join(f'{a} {b} {m} {n} {0.1 * (i + 1):.3f} 0.05' for i, (a, b, m, n) in enumerate(quads))
    path.write_text(f'12\n# x y z\n{el}\n{len(quads)}\n# a b m n r err\n{rows}\n0\n')


def test_filter_tldat_keep_keys(tmp_path):
    src, dst = tmp_path / 'a.tldat', tmp_path / 'b.tldat'
    _tldat(src, [(1, 2, 3, 4), (3, 4, 1, 2), (1, 2, 5, 6), (2, 1, 7, 8)])
    assert D.filter_tldat(src, dst) == (4, 4)                               # default unchanged
    n, ntot = D.filter_tldat(src, dst, keep_keys={(1, 2, 3, 4), (1, 2, 7, 8)})
    assert (n, ntot) == (3, 4)                                              # both orientations of (1,2,3,4) + swap
    lines = dst.read_text().split('\n')
    assert lines[2 + 12] == '3'


@pytest.mark.skipif(not os.path.isfile(os.path.join(RAW_NC, 'st5t01.csv')), reason='NC raw data not present')
def test_real_nc_surveys():
    """Regression on the real NC exports (numbers of the 2026-12-17 analysis)."""
    em = M.build_error_model(RAW_NC, [1, 2, 20], model_pct=5.0)
    r = em.report
    assert (r['n_pairs'] == 4968).all()
    assert r.loc[1, 'recip_med_pct'] == pytest.approx(0.38, abs=0.02)
    assert r.loc[20, 'recip_med_pct'] > 3 * r.loc[1, 'recip_med_pct']
    assert {30, 33}.issubset(em.bad_electrodes)
    assert (r['err_pct'] >= 5.0).all()


def test_scenario_generator_matches_toml():
    """scenario_nc_ERT.toml is the output of the generator; the older blocks are unchanged."""
    with open(os.path.join(NB, 'scenario_nc_ERT.toml')) as f:
        assert f.read() == G.build()


def test_real_data_scenario_layout():
    sc = tomllib.loads(G.build())['scenario']['nc_ERT_ic_SATn_Ks_Archie_an_upd']
    n = len(sc['per_name'])
    for k in ('pert_control_name', 'per_type', 'per_nom', 'per_mean', 'per_sigma', 'per_bounds',
              'sampling_type', 'transf_type'):
        assert len(sc[k]) == n, k
    assert 'thetar_VG' not in sc['per_name'] and 'm_Archie' not in sc['per_name']
    i = sc['per_name'].index('Ks')
    assert sc['pert_control_name'][i] == 'material' and len(sc['per_nom'][i]) == 3
    assert sc['material_layers'] == [list(range(0, 6)), list(range(6, 9)), list(range(9, 15))]
    upd = sc['listUpdateParm']
    assert upd[0] == 'St. var.' and 'Ks0' in upd and 'n_Archie' in upd and not any(u.startswith('thetar') for u in upd)
    assert len(upd) == 1 + 15 + 15 + 3 + 2      # VGP keys per layer: nb6 VGP_CONTROL='material' renames them


def test_row_error_pct_aligned_with_filtered_tldat(tmp_path):
    rng = np.random.default_rng(4)
    for s in (1, 2, 3):
        write_survey(tmp_path / f'st5t{s:02d}.csv', rng)
    em = M.build_error_model(str(tmp_path), [1, 2, 3], cfg=M.FilterConfig(k_max_m=None, recip_max=0.5),
                             model_pct=5.0)
    keys = sorted(em.keep_keys[2])[:5]
    src, dst = tmp_path / 'a.tldat', tmp_path / 'b.tldat'
    quads = [(m, n, a, b) for (a, b, m, n) in keys] + [(1, 2, 30, 31)]     # reciprocal orientation + unknown row
    _tldat(src, quads)
    e = em.row_error_pct(2, str(src))
    assert e.shape == (6,)
    p = em.pairs[2]
    r = em.report.loc[2]
    R = abs(p.loc[[keys[0]], 'Ravg'].iloc[0])
    expect = M.sigma_rel(R, r['a_ohm'], r['b_pct'] / 100, 5.0) * np.sqrt(r['inflation']) * 100
    assert e[0] == pytest.approx(expect)
    assert (e[:5] >= 5.0 * np.sqrt(r['inflation']) - 1e-9).all()
    assert e[5] == pytest.approx(em.error_pct(2))                         # no pair: survey value
    n, _ = D.filter_tldat(src, dst, keep_keys=em.keep_keys[2])
    assert em.row_error_pct(2, str(dst)).shape == (n,) == (5,)


@pytest.mark.skipif(not os.path.isfile(os.path.join(RAW_NC, 'st5t01.csv')), reason='NC raw data not present')
def test_real_nc_row_errors(tmp_path):
    em = M.build_error_model(RAW_NC, [1, 2], model_pct=5.0)
    dst = tmp_path / 'f.tldat'
    n, _ = D.filter_tldat(os.path.join(RAW_NC, 'procdata', 'st5t01.tldat'), dst, keep_keys=em.keep_keys[1])
    e = em.row_error_pct(1, str(dst))
    assert e.shape == (n,) and np.isfinite(e).all() and (e > 0).all()
    # RMS over the rows ~ the per-survey value (the .tldat holds a subset of the kept pairs)
    assert np.sqrt(np.mean(e ** 2)) == pytest.approx(em.error_pct(1), rel=0.2)


def test_halfspace_k_wenner_and_buried():
    E = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]], float)
    assert M.halfspace_k(E, [1], [4], [2], [3])[0] == pytest.approx(2 * np.pi)          # Wenner a = 1 m
    Eb = E.copy(); Eb[:, 2] = -50.0                                                     # deep: full space, k = 4 pi a
    assert M.halfspace_k(Eb, [1], [4], [2], [3])[0] == pytest.approx(4 * np.pi, rel=1e-3)


@pytest.mark.skipif(not os.path.isfile(os.path.join(RAW_NC, 'st5t01.csv')), reason='NC raw data not present')
def test_real_nc_k_from_layout():
    """The instrument k assumes a line array; the half-space k of the real 3D layout matches the sign of the
    measured R (97 % vs 66 %) and gives few negative rhoa."""
    raw_i = M.read_raw_survey(M.raw_csv(RAW_NC, 1))
    raw_h = M.read_raw_survey(M.raw_csv(RAW_NC, 1), M.electrodes_for(RAW_NC, 1))
    ok = raw_h['R'].abs() > 1e-4
    sign = lambda r: np.mean(np.sign(r.loc[ok, 'R']) == np.sign(r.loc[ok, 'k']))
    assert sign(raw_h) > 0.95 and sign(raw_i) < 0.8
    assert (raw_h.loc[ok, 'rho'] < 0).mean() < 0.05
