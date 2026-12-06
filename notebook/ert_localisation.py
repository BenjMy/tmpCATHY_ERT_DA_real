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
