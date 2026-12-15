import sys, glob, numpy as np, xarray as xr
f = glob.glob(f'../simulations/**/*{sys.argv[1]}*params.nc', recursive=True)[0]
print(f); ds = xr.open_dataset(f)
if 'SYN_NC' in f and 'merge' not in f: truth = {'Ks0':2.1e-6,'Ks1':2.3e-6,'Ks2':1.5e-6}
elif 'SYN_NC' in f: truth = {'Ks0':2.2e-6,'Ks1':1.5e-6}
elif 'SYN_HC' in f and 'merge' not in f: truth = {'Ks0':2.5e-6,'Ks1':3.3e-6,'Ks2':1.0e-6,'Ks3':3.0e-7}
else: truth = {}
for v in ds.data_vars:
    if v.startswith('ic') or 'iteration' not in ds[v].dims: continue
    a = ds[v].values; pri, post = a[0], a[-1]; t = truth.get(v.split('_')[0])
    sd = np.nanstd(post)
    print(f"{v:10s} prior {np.nanmedian(pri):.3e} sd {np.nanstd(pri):.2e} | post {np.nanmedian(post):.3e} sd {sd:.2e} | sd/prior {sd/np.nanstd(pri):.2f}" + (f" | post/truth {np.nanmedian(post)/t:.2f} | {(np.nanmedian(post)-t)/sd:+.1f} sd from truth" if t else ""))
