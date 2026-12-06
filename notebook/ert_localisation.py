"""Covariance localisation for the ERT analysis (pyCATHY: enkf_analysis_localized_with_inflation).

pyCATHY multiplies the state-observation covariance by a (n_state x n_obs) matrix, one per DA cycle
(DA.localisationMatrix[cycle]). Here: Gaspari-Cohn weights (compact support 2*L) between every CATHY node and the
centroid of the four electrodes of every quadrupole, 3D distance in the CATHY frame. The zone/node localisation of
pyCATHY refuses ERT data; this one does not. Observation order = the order of the survey file (truth['surveys'][i]['quadrupoles'],
electrode numbers 1-based), which is the order of the data the DA reads."""
import numpy as np

from pyCATHY.DA.localisation import build_localization_matrix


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
        return build_localization_matrix(self.centroids[k], self.nodes, self.L)
