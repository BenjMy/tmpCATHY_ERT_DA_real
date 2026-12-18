"""Shrink a *_states.nc to a few KB: node variables -> mean over 3 node groups (inside the ERT block, 0.5-1 m, >1 m);
all variables without a node dimension (parameters, cycles, flags...) are copied unchanged.
usage: python reduce_states.py <run>_states.nc [truth_NC.pkl] [out.nc]"""
import os, pickle, sys
import numpy as np
import xarray as xr

f = sys.argv[1]
truth = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data/3d/synthetic/NC/truth_NC.pkl')
out = sys.argv[3] if len(sys.argv) > 3 else f.replace('.nc', '_reduced.nc')
ds = xr.open_dataset(f)
n = np.asarray(pickle.load(open(truth, 'rb'))['nodes'])
lo, hi = np.array([1.9, 1.9, -1.2]), np.array([3.1, 3.1, 0.1])        # electrode block
d = np.linalg.norm(np.maximum(np.maximum(lo - n, n - hi), 0), axis=1)
groups = {'inside': d <= 0.01, 'near_0.5_1m': (d > 0.5) & (d <= 1), 'far_gt_1m': d > 1}
nd = [k for k, v in ds.sizes.items() if v == len(n)]
assert len(nd) == 1, f'cannot find the node dimension {dict(ds.sizes)}'
nd = nd[0]
res = xr.Dataset()
for name, v in ds.data_vars.items():
    if nd in v.dims:
        parts = [v.isel({nd: np.flatnonzero(m)}).mean(nd) for m in groups.values()]
        res[name] = xr.concat(parts, dim=xr.DataArray(list(groups), dims='group', name='group'))
        # ensemble spread inside each group (mean over nodes of the std across members) when a member dim exists
        md = [k for k in v.dims if k.startswith('mem') or k.startswith('ens')]
        if md:
            res[name + '_spread'] = xr.concat([v.isel({nd: np.flatnonzero(m)}).std(md[0]).mean(nd) for m in groups.values()],
                                              dim=xr.DataArray(list(groups), dims='group', name='group'))
    else:
        res[name] = v
res = res.assign_coords({k: c for k, c in ds.coords.items() if nd not in c.dims})
res.to_netcdf(out)
print(out, f'{os.path.getsize(out) / 1e3:.0f} kB;', 'variables:', list(res.data_vars))
