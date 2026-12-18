# prior_check_real.py on a synthetic ensemble: a well-spread unbiased ensemble passes, a narrow biased one is flagged.
import numpy as np

import prior_check_real as PC


def _case(bias, spread, n=400, nens=50, seed=0):
    rng = np.random.default_rng(seed)
    truth = rng.normal(1.3, 0.2, n)
    sd = np.full(n, 0.02)
    obs = truth + rng.normal(0, 0.02, n)
    pred = truth[:, None] + bias + rng.normal(0, spread, (n, nens))
    survey = np.repeat([1, 2], n // 2)
    return PC.survey_table(obs, sd, survey, pred)


def test_good_prior_passes():
    t, rank, n = _case(0.0, 0.05)
    assert (t.coverage90 > 0.8).all() and (t.flag == '').all() and n == 50
    assert abs(t.ni_mean).max() < 0.2


def test_narrow_biased_prior_is_flagged():
    t, _, _ = _case(0.15, 0.01)
    assert (t.coverage90 < 0.5).all() and t.flag.str.contains('bias').all()


def test_end_to_end(tmp_path):
    rng = np.random.default_rng(1)
    n, nens = 100, 20
    obs = rng.normal(1.3, 0.2, n)
    np.savez_compressed(tmp_path / 'X_prior_check.npz', obs=obs, sd=np.full(n, .03), survey=np.repeat([1, 2], 50),
                        use_log=True, pred_prior=(obs[:, None] + rng.normal(0, .1, (n, nens))).astype(np.float32),
                        pred_post=(obs[:, None] + rng.normal(0, .03, (n, nens))).astype(np.float32),
                        valid=np.ones(nens, bool), case='NC', scenario='s', with_da=True, holdout='{}')
    tabs = PC.main([str(tmp_path)])
    assert set(tabs) == {'prior', 'post'} and (tmp_path / 'X_prior_check.png').exists()
