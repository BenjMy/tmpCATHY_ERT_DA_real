"""esmda_posterior.py: posterior from the LAST iteration of params.nc (valid members), run.json rewritten."""
import json

import numpy as np
import pytest

xr = pytest.importorskip('xarray')
import esmda_posterior as EP                                    # noqa: E402
import plots_synthetic_helpers as H                             # noqa: E402


def _ds(n_iter=3, n_mem=10, seed=0):
    rng = np.random.default_rng(seed)
    sd = [1.0, 0.3, 0.1, 0.02][:n_iter + 1]
    ks = np.vstack([np.exp(rng.normal(np.log(2e-6), s, n_mem)) for s in sd])
    n = np.vstack([rng.normal(1.4, 0.07 * s, n_mem) for s in sd])
    valid = np.ones(n_mem, bool)
    valid[-1] = False
    n[-1, -1] = 99.0                                             # dropped member, must be ignored
    return xr.Dataset({'Ks0': (('iteration', 'member'), ks), 'n_VG0': (('iteration', 'member'), n),
                       'valid': (('member',), valid), 'alpha': (('iteration',), np.ones(n_iter + 1)),
                       'misfit': (('iteration',), np.linspace(9, 1, n_iter + 1))})


def test_summary_uses_last_iteration_and_valid_members():
    ds = _ds()
    s = EP.posterior_summary(ds)
    assert set(s) == {'Ks0', 'n_VG0'}
    last = ds['n_VG0'].values[-1, :-1]
    assert np.isclose(s['n_VG0']['final_sd'], np.std(last, ddof=1))
    assert np.isclose(s['n_VG0']['final_mean'], last.mean())
    assert s['n_VG0']['n_iter'] == 3 and s['n_VG0']['n_valid'] == 9
    assert 'contraction_log10' in s['Ks0']


def test_fix_run_json_rewrites_final_and_keeps_old(tmp_path):
    pnc = tmp_path / 'RUN_params.nc'
    try:
        _ds().to_netcdf(pnc)
    except ValueError:
        pytest.skip('no netCDF backend (netCDF4 / scipy) installed')
    rj = tmp_path / 'RUN_run.json'
    rj.write_text(json.dumps({'parameters': {'n_VG0': dict(nominal=1.4, prior_sd=0.07, final_mean=1.0, final_sd=0.5,
                                                            n_updates=1)}, 'status': 'finished'}))
    s = EP.fix_run_json(str(pnc))
    run = json.loads(rj.read_text())
    v = run['parameters']['n_VG0']
    assert v['final_sd'] == pytest.approx(s['n_VG0']['final_sd']) and v['n_updates'] == 3
    assert v['final_sd_dict_parm_pert'] == 0.5 and v['final_source'] == 'params.nc last iteration'
    assert run['status'] == 'finished' and 'Ks0' in run['parameters']
    EP.fix_run_json(str(pnc))                                    # idempotent: the original value is not overwritten
    assert json.loads(rj.read_text())['parameters']['n_VG0']['final_sd_dict_parm_pert'] == 0.5


def test_parameter_evolution_prefers_params_ds_over_one_update_dict():
    ds = _ds()
    dpp = {'n_VG0': {'ini_perturbation': np.ones(10), 'update_nb1': np.ones(10)}}
    ev = H.parameter_evolution('n_VG0', dpp, ds)
    assert ev.shape == (4, 10) and np.isnan(ev[-1, -1])
