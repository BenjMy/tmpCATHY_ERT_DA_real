"""run_checks: every check must fire on the problem it was written for and stay quiet on a healthy run (synthetic datasets)."""
import numpy as np
import pytest
import xarray as xr

import run_checks as RC


def _ds(n_ens=32, n_iter=3, n_obs=50, frozen=False, collapse=False, misfit=(3.0, 1.2, 1.15, 1.2), valid=None, n_par=2, seed=0):
    rng = np.random.default_rng(seed)
    data = {}
    for k in range(n_par):
        prior = 2e-6 * np.exp(0.3 * rng.standard_normal(n_ens))
        its = [prior]
        for i in range(n_iter):
            its.append(prior.mean() + (its[-1] - prior.mean()) * (0.002 if collapse else 0.7) + 1e-8 * rng.standard_normal(n_ens))
        data[f'Ks{k}'] = (('iteration', 'member'), np.stack(its))
    base = rng.standard_normal((n_obs, n_ens))
    preds = [base] * (n_iter + 1) if frozen else [base * (1 - 0.1 * i) for i in range(n_iter + 1)]
    data['prediction'] = (('run', 'obs', 'member'), np.stack(preds))
    data['misfit'] = (('run',), np.array(misfit[:n_iter + 1], float))
    data['valid'] = (('member',), np.ones(n_ens, bool) if valid is None else valid)
    return xr.Dataset(data)


def _status(rows, name):
    return next(r['status'] for r in rows if r['check'] == name)


def test_healthy_run_passes():
    rows = RC.check_dataset(_ds(), soil_hashes=['a', 'b', 'c'])
    assert all(r['status'] == 'PASS' for r in rows), rows


def test_frozen_predictions_is_the_soil_write_bug():
    rows = RC.check_dataset(_ds(frozen=True, misfit=(1.208,) * 4))
    assert _status(rows, 'update_reaches') == 'FAIL'
    assert _status(rows, 'misfit_trend') == 'FAIL'


def test_identical_soil_files_fail():
    assert _status(RC.check_dataset(_ds(), soil_hashes=['x', 'x', 'x']), 'soil_files') == 'FAIL'


def test_misfit_floor_and_rise():
    assert _status(RC.check_dataset(_ds(misfit=(4.0, 2.0, 1.9, 1.9))), 'misfit_level') == 'WARN'
    assert _status(RC.check_dataset(_ds(misfit=(5.0, 3.5, 3.4, 3.4))), 'misfit_level') == 'FAIL'
    assert _status(RC.check_dataset(_ds(misfit=(3.0, 1.2, 1.2, 1.6))), 'misfit_trend') == 'WARN'


def test_collapse_and_saturation():
    rows = RC.check_dataset(_ds(collapse=True))
    assert _status(rows, 'collapse') == 'WARN'
    rows = RC.check_dataset(_ds(n_ens=16, n_par=12))
    assert _status(rows, 'members_vs_params') == 'WARN'


def test_valid_members():
    v = np.ones(32, bool); v[:20] = False
    assert _status(RC.check_dataset(_ds(valid=v)), 'valid_members') == 'FAIL'
    v = np.ones(32, bool); v[:5] = False
    assert _status(RC.check_dataset(_ds(valid=v)), 'valid_members') == 'WARN'


def test_truth_distance_and_cli(tmp_path):
    ds = _ds()
    sd = float(np.std(ds['Ks0'].values[-1]))
    far = float(np.median(ds['Ks0'].values[-1])) - 8 * sd
    assert _status(RC.check_dataset(ds, truth={'Ks0': far}), 'truth_distance') == 'WARN'
    p = tmp_path / 'run_params.nc'
    ds.to_netcdf(p)
    assert RC.main([str(p)]) == 0
    assert (tmp_path / 'run_checks.json').exists()
    _ds(frozen=True, misfit=(1.2,) * 4).to_netcdf(tmp_path / 'bad_params.nc')
    assert RC.main([str(tmp_path / 'bad_params.nc')]) == 1
