"""Covariance localisation for the ERT analysis (pyCATHY: enkf_analysis_localized_with_inflation).

pyCATHY multiplies the state-observation covariance by a (n_state x n_obs) matrix, one per DA cycle
(DA.localisationMatrix[cycle]). Here: Gaspari-Cohn weights (compact support 2*L) between every CATHY node and the
centroid of the four electrodes of every quadrupole, 3D distance in the CATHY frame. The zone/node localisation of
pyCATHY refuses ERT data; this one does not. Observation order = the order of the survey file (truth['surveys'][i]['quadrupoles'],
electrode numbers 1-based), which is the order of the data the DA reads."""
import numpy as np
from scipy.spatial.distance import cdist

from pyCATHY.DA.localisation import build_localization_matrix, gaspari_cohn

FILTER_NAME = 'enkf_localized_consistent'


def quad_centroids(quadrupoles, electrodes):
    """quadrupoles (n,4) 1-based electrode numbers, electrodes (n_el,3) -> centroids (n,3)."""
    q = np.asarray(quadrupoles, dtype=int) - 1
    assert q.min() >= 0 and q.max() < len(electrodes), f"electrode numbers {q.min() + 1}..{q.max() + 1} vs {len(electrodes)} electrodes"
    return np.asarray(electrodes, float)[q].mean(axis=1)


class LocalisationPerCycle:
    """Sequence-like: self[k] = matrix of DA cycle k (built on demand, 1936 x ~4600 float64 = 70 MB, not kept)."""

    def __init__(self, nodes, electrodes, quadrupoles_per_cycle, L):
        assert L > 0
        self.nodes, self.L = np.asarray(nodes, float), float(L)
        self.centroids = [quad_centroids(q, electrodes) for q in quadrupoles_per_cycle]

    def __len__(self):
        return len(self.centroids)

    def __getitem__(self, k):
        """(n_state + 4, n_obs): rows [:n_state] = state-obs weights; rows n_state..n_state+2 = the observation centroids and
        the last row = L. The extra rows make the observation positions travel with the columns when pyCATHY drops the
        rejected quadrupoles (it slices the columns of this matrix), so the filter can taper the obs-obs covariance too."""
        w = build_localization_matrix(self.centroids[k], self.nodes, self.L)
        return np.vstack([w, self.centroids[k].T, np.full((1, w.shape[1]), self.L)])


def enkf_localized_consistent(data, data_cov, state, param, predict_obs, M, inflate_states=1.0, inflate_params=1.0,
                              jitter_params=0.0, perturb_obs=True, perturb_obs_center=False):
    """Stochastic EnKF (augmented state + parameters) with a CONSISTENT localisation.

    pyCATHY's enkf_analysis_localized_with_inflation tapers only the state-observation covariance P_xo; the gain then
    uses the untapered obs-obs covariance, and with thousands of correlated data and few members the increments blow up
    (tests/test_ert_localisation.py, toy and real). Here K_states = (L_xo o P_xo)(L_oo o P_oo + R)^-1 with L_oo from the same
    Gaspari-Cohn weights on the observation positions. Parameters are global: they use the untapered P_oo (the plain
    EnKF update). M = matrix of LocalisationPerCycle (state rows + positions + L) or a plain (n_state, n_obs) matrix
    (then only the cross-covariance is tapered, no obs-obs taper)."""
    from pyCATHY.DA.enkf import _sample_obs_noise
    N, n = state.shape[1], state.shape[0]
    R = np.asarray(data_cov, float)
    A = state - state.mean(1, keepdims=True)
    Ap = param - param.mean(1, keepdims=True)
    B = predict_obs - predict_obs.mean(1, keepdims=True)
    innov = data.reshape(-1, 1) - predict_obs
    if perturb_obs:
        innov = innov + _sample_obs_noise(data_cov, N, perturb_obs_center)
    Poo = B @ B.T / (N - 1)
    Lxo = M[:n]
    if M.shape[0] == n + 4:
        Loo = gaspari_cohn(cdist(M[n:n + 3].T, M[n:n + 3].T), float(M[n + 3, 0]))
        w_loc = np.linalg.solve(Poo * Loo + R, innov)
    else:
        w_loc = np.linalg.solve(Poo + R, innov)
    w_glob = np.linalg.solve(Poo + R, innov)
    analysis = state + ((A @ B.T) / (N - 1) * Lxo) @ w_loc
    analysis_param = param + ((Ap @ B.T) / (N - 1)) @ w_glob
    if inflate_states != 1.0:
        m = analysis.mean(1, keepdims=True)
        analysis = m + inflate_states * (analysis - m)
    if inflate_params != 1.0:
        m = analysis_param.mean(1, keepdims=True)
        analysis_param = m + inflate_params * (analysis_param - m)
    if jitter_params > 0.0:
        analysis_param = analysis_param + np.random.normal(0, jitter_params, analysis_param.shape)
    aug = np.vstack([state, param])
    return [aug, aug.mean(1, keepdims=True), aug - aug.mean(1, keepdims=True), innov, predict_obs.mean(1, keepdims=True), B,
            Poo + R, w_glob, A, analysis, analysis_param]


def _adapter(data, data_cov, param, state, prediction, config):
    from pyCATHY.DA.analysis import _from_enkf
    r = enkf_localized_consistent(data, data_cov, state, param, prediction, config.localisation_matrix,
                                  inflate_states=config.inflation_states, inflate_params=config.inflation_params,
                                  jitter_params=config.jitter_params, perturb_obs=config.perturb_obs,
                                  perturb_obs_center=config.perturb_obs_center)
    return _from_enkf(r, transpose_param=True)


def register():
    """Add the filter to pyCATHY's registry (idempotent). Use DA_type = FILTER_NAME."""
    from pyCATHY.DA import analysis as A
    A.ANALYSES[FILTER_NAME] = _adapter
    A.INFLATION_CONVENTION[FILTER_NAME] = "std factor on the analysis (std x a), states and parameters apart"
    for nm in ('_STOCHASTIC_ENKF', '_PERTURBS_OBS'):
        t = getattr(A, nm)
        if FILTER_NAME not in t:
            setattr(A, nm, tuple(t) + (FILTER_NAME,))
    return FILTER_NAME


# -----------------------------------------------------------------------------------------------------------------
# Local particle filter (states local, parameters global)
# -----------------------------------------------------------------------------------------------------------------
PF_FILTER_NAME = 'pf_localized'


def _tempered_weights(loglik, frac, n_iter=40):
    """Normalised weights exp(beta * loglik) per row, beta in (0, 1] per row chosen so that N_eff >= frac * N
    (bisection on log beta; beta = 1 when the exact weights already satisfy it). loglik: (rows, N)."""
    ll = loglik - loglik.max(axis=1, keepdims=True)

    def neff(beta):
        w = np.exp(beta[:, None] * ll)
        w /= w.sum(axis=1, keepdims=True)
        return 1.0 / (w ** 2).sum(axis=1), w

    n = ll.shape[1]
    beta = np.ones(ll.shape[0])
    ne, w = neff(beta)
    bad = ne < frac * n
    if bad.any():
        lo, hi = np.full(bad.sum(), 1e-12), np.ones(bad.sum())
        for _ in range(n_iter):
            mid = np.sqrt(lo * hi)
            ok = neff_rows(ll[bad], mid) >= frac * n
            lo, hi = np.where(ok, mid, lo), np.where(ok, hi, mid)
        beta[bad] = lo
        ne, w = neff(beta)
    return w, beta, ne


def neff_rows(ll, beta):
    w = np.exp(beta[:, None] * ll)
    w /= w.sum(axis=1, keepdims=True)
    return 1.0 / (w ** 2).sum(axis=1)


def _systematic_indices(w, u):
    """Systematic resampling of every row of w (rows, N) with the SAME offset u in [0,1) for all rows (neighbouring
    nodes with similar weights then pick the same particles: no salt-and-pepper fields). Returns int (rows, N)."""
    rows, n = w.shape
    cdf = np.cumsum(w, axis=1)
    cdf[:, -1] = 1.0
    pos = (u + np.arange(n)) / n
    return np.minimum((cdf[:, :, None] < pos[None, None, :]).sum(axis=1), n - 1)


def pf_localized(data, data_cov, state, param, predict_obs, M, temper_neff_frac=0.5, jitter_state=0.0, jitter_param=0.0,
                 rng=None):
    """Local particle filter for the ERT analysis.

    A particle filter weights whole members with ONE likelihood of ~4600 data: with N=16 the weights collapse to a single
    member (or, tempered, to a weak update) and the spatial information of the data is not used. Here every state node j
    has its own weights  w_ij ~ exp(-beta_j/2 * sum_k rho_jk z_ik^2),  z = (d - H x_i)/sigma, rho = Gaspari-Cohn weight of the
    node-quadrupole distance (the same matrix as the localised EnKF, zero beyond 2L): only the data near the node count.
    beta_j in (0,1] (likelihood tempering) keeps N_eff >= temper_neff_frac * N at every node. States are resampled per
    node with systematic resampling and one random offset shared by all nodes (coherent fields). PARAMETERS are global:
    weights with all data (rho = 1), tempered the same way, resampled with the same offset; they are NOT consistent with
    the state patchwork of each member (a known limit of the local PF with parameters; Poterjoy 2016, Penny & Miyoshi 2016).
    Diagonal observation errors only (sigma = sqrt(diag(data_cov))).
    state (n_state, N), param (n_param, N), predict_obs (n_obs, N) or (N, n_obs); M as for the localised EnKF."""
    rng = np.random.default_rng() if rng is None else rng
    n_state, N = state.shape
    obs = np.asarray(predict_obs, float)
    if obs.shape[0] == N and obs.shape[1] != N:
        obs = obs.T
    d = np.asarray(data, float).reshape(-1)
    sig = np.sqrt(np.diag(data_cov)) if np.ndim(data_cov) == 2 else np.sqrt(np.asarray(data_cov, float))
    z2 = ((d[:, None] - obs) / sig[:, None]) ** 2                         # (n_obs, N)
    rho = np.asarray(M)[:n_state]                                        # (n_state, n_obs)
    w, beta, neff = _tempered_weights(-0.5 * rho @ z2, temper_neff_frac)  # local weights
    u = rng.random()
    idx = _systematic_indices(w, u)
    new_state = np.take_along_axis(state, idx, axis=1)
    if jitter_state > 0:
        new_state = new_state + jitter_state * rng.standard_normal(new_state.shape)
    wg, bg, ng = _tempered_weights(-0.5 * z2.sum(axis=0, keepdims=True), temper_neff_frac)
    ig = _systematic_indices(wg, u)[0]
    new_param = param[:, ig] if param.size else param
    if jitter_param > 0 and param.size:
        new_param = new_param * np.exp(jitter_param * rng.standard_normal(new_param.shape))
    extra = dict(weights=wg[0], n_eff=float(ng[0]), n_eff_raw=float(ng[0]), beta=float(bg[0]), resampled=True,
                 observation=obs, n_eff_local_mean=float(neff.mean()), beta_local_median=float(np.median(beta)),
                 parents_distinct_mean=float(np.mean([len(np.unique(r)) for r in idx])))
    return new_state, new_param, extra


def _pf_adapter(data, data_cov, param, state, prediction, config):
    from pyCATHY.DA.analysis import AnalysisResult
    M = config.localisation_matrix
    assert M is not None, 'pf_localized needs DA.localisationMatrix (ert_localisation.LocalisationPerCycle)'
    frac = 0.5 if config.pf_temper_neff_frac is None else config.pf_temper_neff_frac
    st, pa, extra = pf_localized(data, data_cov, state, param, prediction, M, temper_neff_frac=frac,
                                 jitter_state=config.pf_jitter_std_state, jitter_param=config.pf_jitter_std_param)
    return AnalysisResult(analysis=st, analysis_param=pa.T, extra=extra)


def register_pf():
    """Add the local PF to pyCATHY's registry (idempotent). Use DA_type = PF_FILTER_NAME."""
    from pyCATHY.DA import analysis as A
    A.ANALYSES[PF_FILTER_NAME] = _pf_adapter
    A.INFLATION_CONVENTION[PF_FILTER_NAME] = "ignored (local particle filter; see pf_* options)"
    return PF_FILTER_NAME
