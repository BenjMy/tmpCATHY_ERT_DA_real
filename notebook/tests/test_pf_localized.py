"""Local particle filter: nodes far from the data keep their prior diversity, the observed node follows the data."""
import numpy as np

import ert_localisation as EL


def _toy(seed=0, N=16, n_nodes=40, n_obs=30):
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 10, n_nodes)
    xo = np.linspace(0, 2, n_obs)                           # data only in the first 2 m
    state = rng.normal(0, 1, (n_nodes, N))                  # states = the observed quantity at the node
    obs = np.stack([np.interp(xo, x, state[:, i]) for i in range(N)], axis=1)
    truth = np.zeros(n_nodes)
    d = np.interp(xo, x, truth)
    R = np.eye(n_obs) * 0.1 ** 2
    dist = np.abs(x[:, None] - xo[None, :])
    from pyCATHY.DA.localisation import gaspari_cohn
    M = gaspari_cohn(dist, 1.0)
    return x, state, obs, d, R, M, rng


def test_local_pf_keeps_far_diversity_and_moves_near_nodes():
    x, state, obs, d, R, M, rng = _toy()
    param = rng.normal(0, 1, (2, state.shape[1]))
    st, pa, ex = EL.pf_localized(d, R, state, param, obs, M, temper_neff_frac=0.5, rng=np.random.default_rng(1))
    far = x > 5                                             # beyond 2 L + data extent: rho = 0 -> weights uniform
    assert far.sum() > 10
    assert np.allclose(np.sort(st[far], axis=1), np.sort(st[far], axis=1))
    # uniform weights + systematic resampling = every member kept exactly once (up to order): same values
    assert np.allclose(np.sort(st[far], axis=1), np.sort(state[far], axis=1))
    near = x < 1.5
    assert np.abs(st[near].mean()) < np.abs(state[near].mean()) + 1e-12 or np.std(st[near]) < np.std(state[near])
    assert st.shape == state.shape and pa.shape == param.shape and ex['n_eff'] >= 0.5 * state.shape[1] - 1e-6
    assert ex['n_eff_local_mean'] >= 0.5 * state.shape[1] - 1e-6


def test_tempering_bounds_neff_and_exact_weights_when_flat():
    ll = np.vstack([np.zeros(8), np.linspace(0, -400, 8)])
    w, beta, ne = EL._tempered_weights(ll, 0.5)
    assert np.isclose(beta[0], 1.0) and ne[0] > 7.99
    assert ne[1] >= 4 - 1e-6 and beta[1] < 1
    assert np.allclose(w.sum(axis=1), 1)


def test_shared_offset_gives_same_parents_for_equal_weights():
    w = np.tile(np.array([0.1, 0.2, 0.3, 0.4]), (5, 1))
    idx = EL._systematic_indices(w, 0.3)
    assert (idx == idx[0]).all()
