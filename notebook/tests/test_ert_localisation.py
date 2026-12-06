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
    m0, m1 = loc[0], loc[1]
    assert m0.shape == (3, 1) and m1.shape == (3, 2) and len(loc) == 2         # (n_state, n_obs of THAT cycle)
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
    m = loc[0]
    assert m.shape == (len(t['nodes']), 2837)
    reach = (m.max(1) > 0)                                                      # nodes touched by at least one observation
    assert 0.05 < reach.mean() < 0.6                                            # a neighbourhood of the block, not the whole domain
    far = np.asarray(t['nodes'])[:, :2].min(1) < 0.3                            # domain corner/edge, > 1 m from the block
    assert not reach[far].any()
