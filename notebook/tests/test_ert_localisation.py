"""ERT covariance localisation: shape, weights, order of the observations, real twin geometry."""
import os
import pickle
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
pytest.importorskip('pyCATHY')
import ert_localisation as EL  # noqa: E402

EL_POS = np.array([[0., 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]])
NODES = np.array([[0., 0, 0], [1.5, 0, 0], [30, 0, 0]])


def test_centroid_is_the_mean_of_the_four_electrodes_and_numbers_are_one_based():
    c = EL.quad_centroids([[1, 2, 3, 4]], EL_POS)
    assert np.allclose(c, [[1.5, 0, 0]])
    with pytest.raises(AssertionError):
        EL.quad_centroids([[0, 1, 2, 3]], EL_POS)           # 0-based numbers are rejected


def test_matrix_weights_follow_distance_and_vanish_beyond_2L():
    loc = EL.LocalisationPerCycle(NODES, EL_POS, [[[1, 2, 3, 4]], [[1, 1, 2, 2], [3, 3, 4, 4]]], L=1.0)
    m0, m1 = loc[0][:3], loc[1][:3]                                             # rows [:n_state] = the weights; 4 more rows carry the positions and L
    assert loc[0].shape == (7, 1) and loc[1].shape == (7, 2) and len(loc) == 2  # (n_state + 4, n_obs of THAT cycle)
    assert m0[1, 0] == pytest.approx(1.0)                                       # node on the centroid
    assert 0 < m0[0, 0] < 1 and m0[2, 0] == 0                                   # 1.5 m away: tapered; 30 m: zero
    assert m1[0, 0] > m1[0, 1]                                                  # column j = observation j (order kept)


def test_real_twin_obs_sit_in_the_block_and_the_taper_reaches_only_a_neighbourhood():
    f = os.path.join(os.path.dirname(__file__), '..', '..', 'data', '3d', 'synthetic', 'NC', 'truth_NC.pkl')
    if not os.path.isfile(f):
        pytest.skip('no synthetic truth')
    import model_config as MC
    from pyCATHY.ERT.alignment import transform_points
    t = pickle.load(open(f, 'rb'))
    root = os.path.join(os.path.dirname(__file__), '..', '..')
    el = transform_points(MC.load_ert_electrodes(MC.ert_paths(root, 'NC')['sequence']), tuple(t['ert_frame']['signs']), tuple(t['ert_frame']['shift']))
    loc = EL.LocalisationPerCycle(t['nodes'], el, [t['surveys'][0]['quadrupoles'], t['surveys'][1]['quadrupoles']], L=0.5)
    assert len(loc.centroids[0]) == 2837 and len(loc.centroids[1]) == len(t['surveys'][1]['quadrupoles'])
    assert loc.centroids[0].min() >= el.min() - 1e-9 and (loc.centroids[0] <= el.max(0) + 1e-9).all()
    m = loc[0][:len(t['nodes'])]
    assert loc[0].shape == (len(t['nodes']) + 4, 2837)
    reach = (m.max(1) > 0)                                                      # nodes touched by at least one observation
    assert 0.05 < reach.mean() < 0.6                                            # a neighbourhood of the block, not the whole domain
    far = np.asarray(t['nodes'])[:, :2].min(1) < 0.3                            # domain corner/edge, > 1 m from the block
    assert not reach[far].any()


def _toy(seed=0, n=300, m=600, N=16):
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 10, n); xo = rng.uniform(4, 6, m)
    C = np.exp(-np.abs(x[:, None] - x[None]) / 1.0)
    Lc = np.linalg.cholesky(C + 1e-8 * np.eye(n)); truth = Lc @ rng.standard_normal(n)
    H = np.exp(-np.abs(xo[:, None] - x[None]) / 0.3); H /= H.sum(1, keepdims=True)
    sig = 0.02; y = H @ truth + sig * rng.standard_normal(m)
    X = 0.7 * (Lc @ rng.standard_normal((n, N)))
    nodes = np.c_[x, np.zeros(n), np.zeros(n)]; cent = np.c_[xo, np.zeros(m), np.zeros(m)]
    return x, truth, H, y, sig, X, nodes, cent


def test_consistent_filter_equals_plain_enkf_without_taper_and_beats_cross_only_taper():
    from pyCATHY.DA import enkf
    from pyCATHY.DA.localisation import build_localization_matrix
    x, truth, H, y, sig, X, nodes, cent = _toy()
    R = sig ** 2 * np.eye(len(y)); par = np.zeros((1, X.shape[1])); P = H @ X

    def run(fn, *a, **k):
        np.random.seed(5)
        return fn(y, R, X, par, P, *a, **k)

    ref = run(enkf.enkf_analysis_localized_with_inflation, None, Sakov=False, inflate_states=1.0, inflate_params=1.0,
              jitter_params=0.0, perturb_obs=True)[9]
    ones = np.vstack([np.ones((len(x), len(y))), cent.T, np.full((1, len(y)), 1e6)])   # L = 1e6 m: no taper
    full = run(EL.enkf_localized_consistent, ones)[9]
    assert np.allclose(full, ref, atol=1e-6)                                          # no taper = the plain EnKF

    loc = EL.LocalisationPerCycle(nodes, np.zeros((1, 3)), [[[1, 1, 1, 1]]], 1.0)     # only to get the layout
    w = build_localization_matrix(cent, nodes, 1.0)
    M = np.vstack([w, cent.T, np.full((1, len(y)), 1.0)])
    both = run(EL.enkf_localized_consistent, M)[9]
    cross_only = run(enkf.enkf_analysis_localized_with_inflation, w, Sakov=False, inflate_states=1.0, inflate_params=1.0,
                     jitter_params=0.0, perturb_obs=True)[9]
    rms = lambda a: float(np.sqrt(((a.mean(1) - truth) ** 2).mean()))
    inc = lambda a: float(np.sqrt(((a - X) ** 2).mean()))
    assert inc(cross_only) > 3 * inc(both)                                            # the pyCATHY filter blows up
    assert rms(both) < rms(X) and rms(both) < rms(full)                               # consistent taper: better than prior and plain
    assert np.allclose(both[np.abs(x - 5) > 3.1], X[np.abs(x - 5) > 3.1])             # untouched beyond 2 L of the obs


def test_filter_registers_in_pycathy_and_survives_column_masking():
    from pyCATHY.DA import analysis as A
    name = EL.register(); EL.register()
    assert name in A.ANALYSES and name in A.INFLATION_CONVENTION and A._STOCHASTIC_ENKF.count(name) == 1
    loc = EL.LocalisationPerCycle(NODES, EL_POS, [[[1, 2, 3, 4], [1, 1, 2, 2], [3, 3, 4, 4]]], L=1.0)
    M = loc[0]; keep = np.array([True, False, True])
    assert M.shape == (len(NODES) + 4, 3) and M[:, keep].shape[1] == 2             # pyCATHY slices the columns: positions follow
    assert np.allclose(M[len(NODES) + 3], 1.0) and np.allclose(M[len(NODES):len(NODES) + 3, 0], [1.5, 0, 0])   # L row; centroid of obs 0


def test_parameter_inflation_and_jitter_widen_only_the_parameters():
    x, truth, H, y, sig, X, nodes, cent = _toy()
    R = sig ** 2 * np.eye(len(y)); par = np.random.default_rng(1).standard_normal((2, X.shape[1])) * 0.3
    M = np.vstack([np.ones((len(x), len(y))), cent.T, np.full((1, len(y)), 1e6)])

    def run(**k):
        np.random.seed(3)
        return EL.enkf_localized_consistent(y, R, X, par, H @ X, M, **k)
    base, infl, jit = run(), run(inflate_params=3.0), run(jitter_params=1.0)
    sd = lambda r: r[10].std(1).mean()
    assert sd(infl) == pytest.approx(3 * sd(base), rel=1e-6) and sd(jit) > 3 * sd(base)
    assert np.allclose(infl[9], base[9]) and np.allclose(jit[9], base[9])               # the states are not touched
