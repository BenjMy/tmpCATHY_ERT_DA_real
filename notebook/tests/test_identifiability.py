import os, sys, tempfile
import numpy as np, xarray as xr
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from identifiability_from_esmda import analyse


def _synthetic(n=64, nobs=500, seed=0):
    rng = np.random.default_rng(seed)
    lk = rng.normal(0, 0.4, (n, 3))                      # log10 Ks deviations
    ks = 2e-6 * 10 ** lk
    J = np.zeros((nobs, 3))
    J[:, 0] = rng.uniform(0.15, 0.3, nobs)               # strong
    J[:, 1] = rng.uniform(0.005, 0.01, nobs)             # weak
    J[:, 2] = 0.0                                        # none
    pred = 1.5 + J @ lk.T + rng.normal(0, 0.003, (nobs, n))
    return ks, pred


def test_identifiable_vs_not():
    ks, pred = _synthetic()
    o = analyse(ks, pred, 0.0434, verbose=False)['noise only']
    assert o['ratio'][0] < 0.2, o['ratio']              # strongly constrained
    assert o['ratio'][2] > 0.95, o['ratio']             # no sensitivity -> prior
    assert o['ratio'][1] > o['ratio'][0]


def test_cli_roundtrip():
    from identifiability_from_esmda import main
    ks, pred = _synthetic()
    ds = xr.Dataset({f'Ks{k}': (('iteration', 'member'), np.stack([ks[:, k]] * 2)) for k in range(3)})
    ds['prediction'] = (('run', 'obs', 'member'), np.stack([pred, pred]).astype('float32'))
    with tempfile.TemporaryDirectory() as t:
        f = os.path.join(t, 'x_params.nc'); ds.to_netcdf(f)
        sys.argv = ['x', f]
        main()


if __name__ == '__main__':
    test_identifiable_vs_not(); test_cli_roundtrip(); print('ok')
