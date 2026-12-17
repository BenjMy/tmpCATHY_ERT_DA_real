# =============================================================================
# Truth-aware helpers of plots_synthetic.py (pure numpy / pandas: no pyCATHY import, unit-tested)
# =============================================================================
# df_DA layout (see nb5_plot_helpers.py): LONG table, one row per (cycle 'time', member 'Ensemble_nb', node);
# the node id is the position inside each (time, member, OL) block. Cycle c = state at the END of window c =
# atm_times[c]. truth['sw'] / ['psi'] are [time, node] arrays at truth['sw_time'] (nb6).
import json
import os
import re

import numpy as np
import pandas as pd

import project_paths as PP

PP.use_da_diagnostics()

HOUR = 3600.0
STATE_COL = {'sw': 'sw_bef_update_', 'psi': 'psi_bef_update'}
SOIL_COLUMN = {'SATCELL_VG': 'VGPSATCELL', 'n_VG': 'VGNCELL', 'thetar_VG': 'VGRMCCELL', 'Ks': 'PERMX'}


# -----------------------------------------------------------------------------
# runs
# -----------------------------------------------------------------------------
def collect_runs(sim_dir, prefix='SYN_'):
    """Table of the runs with a run_meta.json (written by nb7): one row per run."""
    rows = []
    for d in sorted(os.listdir(sim_dir)) if os.path.isdir(sim_dir) else []:
        f = os.path.join(sim_dir, d, 'run_meta.json')
        if not (d.startswith(prefix) and d.endswith('_meta') and os.path.isfile(f)):
            continue
        with open(f) as fh:
            m = json.load(fh)
        rows.append(dict(run=m.get('run', d[:-5]), case=m.get('case'), scenario=m.get('scenario'),
                         da={'pf': 'pf', 'esmda': 'esmda'}.get(str(m.get('da_type')), 'enkf'), nens=m.get('nens'), seed=m.get('seed'),
                         with_da=m.get('with_da'), prior_bias=m.get('prior_bias'), status=m.get('status'),
                         n_par=m.get('n_updated_parameters', 0), truth=m.get('truth')))
    return pd.DataFrame(rows)


def pair_open_loop(runs):
    """For every DA run the name of its open-loop run (same case/scenario/nens/seed/bias, with_da False), or None."""
    key = ['case', 'scenario', 'nens', 'seed', 'prior_bias']
    ol = runs[runs['with_da'] == False]  # noqa: E712
    lut = {tuple(r[k] for k in key): r['run'] for _, r in ol.iterrows()}
    return {r['run']: lut.get(tuple(r[k] for k in key)) for _, r in runs[runs['with_da'] == True].iterrows()}  # noqa: E712


# -----------------------------------------------------------------------------
# df_DA -> arrays
# -----------------------------------------------------------------------------
def ensemble_array(df, col, ol=False, nodes=None, mask_rejected=True):
    """df_DA -> (cycles, members, array[n_cycle, n_member, n_node]).

    ol selects the open-loop rows; nodes (optional) = node ids to keep; rejected members (DA rows only) are NaN.
    """
    keys = ['time', 'Ensemble_nb', 'OL']
    use = [c for c in keys + ['rejected', 'idnode', col] if c in df.columns]
    d = df[use].copy()
    d['OL'] = d['OL'].astype(bool)
    d = d[d['OL'] == bool(ol)]
    assert len(d), f"no rows with OL={ol}"
    if 'idnode' not in d.columns:                       # legacy table: the node id is the position in the block
        d['idnode'] = d.groupby(['time', 'Ensemble_nb'], sort=False).cumcount().to_numpy()
    cycles = np.sort(d['time'].unique())
    members = np.sort(d['Ensemble_nb'].unique())
    if nodes is None:                                    # nodes present at EVERY cycle (node subsets: store_full='analysis')
        cnt = d.groupby('idnode')['time'].nunique()
        node_ids = np.sort(cnt.index[cnt == cycles.size].to_numpy())
    else:
        node_ids = np.asarray(sorted(set(map(int, nodes))))
    d = d[d['idnode'].isin(node_ids)]
    it = np.searchsorted(cycles, d['time'].to_numpy())
    im = np.searchsorted(members, d['Ensemble_nb'].to_numpy())
    inn = np.searchsorted(node_ids, d['idnode'].to_numpy())
    arr = np.full((cycles.size, members.size, node_ids.size), np.nan)
    v = d[col].to_numpy(dtype=float)
    if mask_rejected and 'rejected' in d.columns and not ol:
        v = np.where(d['rejected'].to_numpy() > 0, np.nan, v)
    arr[it, im, inn] = v
    return cycles, members, node_ids, arr


def ensemble_array_ds(ds, field, nodes=None):
    """xarray Dataset of the states (StateStore.to_xarray / <project>_states.nc) -> (cycles, members, node_ids, array)
    in the layout of ``ensemble_array``. ``field``: 'sw' | 'psi' | 'analysis' (psi/sw are the values BEFORE the update).
    Rejected members are already NaN."""
    if nodes is not None:
        want = np.asarray(sorted(set(map(int, nodes))))
        have = np.isin(want, ds['node'].values)
        if not have.all():                               # node-subset states (store_full='analysis'): NaN where not stored
            print(f"  [ensemble_array_ds] {int((~have).sum())}/{want.size} requested nodes not stored: filled with NaN "
                  f"(scores use the {int(have.sum())} stored nodes)", flush=True)
            if not have.any():
                raise KeyError("none of the requested nodes is in the states 'node' index")
        ds = ds.reindex(node=want)
    a = ds[field].transpose('cycle', 'member', 'node').values.astype(float)
    return ds['cycle'].values, ds['member'].values, ds['node'].values, a


def cycles_to_seconds(cycles, atm_times):
    atm = np.asarray(atm_times, dtype=float)
    c = np.asarray(cycles)
    return atm[np.round(c).astype(int)] if c.size and c.max() <= len(atm) - 1 else c.astype(float)


def truth_on_times(truth_field, truth_time, t_s, nodes=None, tol=1.0):
    """truth [time, node] at the times t_s [s] (exact output times; error if missing) -> [len(t_s), n_node]."""
    tt = np.asarray(truth_time, dtype=float)
    idx = []
    for t in np.atleast_1d(t_s):
        i = int(np.argmin(np.abs(tt - t)))
        assert abs(tt[i] - t) <= tol, f"truth has no output at t={t} s (nearest {tt[i]})"
        idx.append(i)
    out = np.asarray(truth_field)[idx]
    return out if nodes is None else out[:, np.asarray(nodes, dtype=int)]


# -----------------------------------------------------------------------------
# scores (ens: [n_t, n_member, n_node], y: [n_t, n_node]): da_diagnostics.scores
# -----------------------------------------------------------------------------
from da_diagnostics.scores import crps_ensemble, ensemble_scores, split_means  # noqa: E402,F401
from da_diagnostics.scores import align_on_time as _align_on_time  # noqa: E402
from da_diagnostics.scores import summarize_run as _summarize_run  # noqa: E402


def nodes_in_box(points, lo, hi):
    """Boolean mask of the nodes inside the box [lo, hi] (3 coordinates each, CATHY frame)."""
    p = np.asarray(points, float)
    return np.all((p >= np.asarray(lo)) & (p <= np.asarray(hi)), axis=1)


def align_on_time(sc_ol, t_target, tol_h=0.01):
    """Open-loop scores at the DA times [h] (da_diagnostics.scores.align_on_time, tolerance in hours)."""
    return _align_on_time(sc_ol, t_target, tol_h)


def summarize_run(sc_da, sc_ol=None, t_from_h=None, t_h=None):
    """One row of the summary table (da_diagnostics.scores.summarize_run; times in hours since irrigation)."""
    return _summarize_run(sc_da, sc_ol, t_from_h, t_h)


# -----------------------------------------------------------------------------
# parameters vs truth
# -----------------------------------------------------------------------------
def split_parm_name(name):
    m = re.match(r'^(.*?)(\d+)$', name)
    return (m.group(1), int(m.group(2))) if m else (name, None)


def truth_of_parameter(name, scenario, soil_table, archie_truth):
    """True value of a scenario parameter: Archie scalars from archie_truth {'a','m','n'}; layered parameters = mean
    of the truth soil table over the rows of the group (control 'material': all zones; 'zone_material': that zone).
    Returns None when it cannot be resolved."""
    if name in ('a_Archie', 'm_Archie', 'n_Archie'):
        return float(archie_truth[name[0]])
    fam, g = split_parm_name(name)
    if fam not in SOIL_COLUMN or g is None or fam not in scenario['per_name']:
        return None
    ctl = scenario['pert_control_name'][scenario['per_name'].index(fam)]
    col = soil_table[SOIL_COLUMN[fam]].astype(float)
    if ctl == 'zone_material':
        z, layers = scenario['zone_material_layers'][g]
        rows = [(int(zz), l) for zz in (z if isinstance(z, (list, tuple)) else [z]) for l in layers]   # a group may span zones
    elif ctl == 'material':
        zones = soil_table.index.get_level_values(0).unique()
        rows = [(z, l) for z in zones for l in scenario['material_layers'][g]]
    else:
        return None
    return float(np.nanmean(col.reindex(rows).to_numpy()))


def parm_evolution(entry):
    """dict_parm_pert[p] -> [n_cycle + 1, n_member] (prior, then each analysed ensemble)."""
    rows = [np.ravel(np.asarray(entry['ini_perturbation'], float))]
    ks = sorted(int(k[len('update_nb'):]) for k in entry if str(k).startswith('update_nb'))
    rows += [np.ravel(np.asarray(entry[f'update_nb{k}'], float)) for k in ks]
    n = max(len(r) for r in rows)
    return np.vstack([np.pad(r, (0, n - len(r)), constant_values=np.nan) for r in rows])


def nearest_index(t_array, t):
    """Position of the element of t_array closest to t (same instant, not same position); None if t_array is empty."""
    a = np.asarray(t_array, float).ravel()
    return int(np.argmin(np.abs(a - t))) if a.size else None


def parameter_evolution(name, dpp, params_ds=None):
    """[n_step + 1, n_member] ensemble of one parameter.

    ES-MDA: from params_ds (<project>_params.nc, every iterate, one variable per parameter, dims (iteration, member) or
    (member, iteration)) whenever it holds the parameter; members flagged invalid (variable 'valid') are set to NaN.
    params_ds wins over dict_parm_pert because the ES-MDA dict_parm_pert holds only the prior and ONE update, which is
    not the final posterior. Sequential filters: from dict_parm_pert (prior, then each analysed ensemble).
    Raises KeyError when neither holds the parameter."""
    if params_ds is not None and name in params_ds:
        v = params_ds[name]
        arr = np.asarray(v, float)
        dims = [str(d).lower() for d in getattr(v, 'dims', ())]
        if arr.ndim == 2 and len(dims) == 2 and any(k in dims[0] for k in ('member', 'ens')):
            arr = arr.T                                       # -> (iteration, member)
        if 'valid' in params_ds and arr.ndim == 2:
            ok = np.asarray(params_ds['valid']).astype(bool).ravel()
            if ok.size == arr.shape[1] and ok.any():
                arr = arr.copy()
                arr[:, ~ok] = np.nan
        return arr
    if isinstance(dpp, dict) and isinstance(dpp.get(name), dict) and 'ini_perturbation' in dpp[name]:
        return parm_evolution(dpp[name])
    raise KeyError(f"no ensemble stored for parameter '{name}'")


def parameter_table(dpp, names, scenario, soil_table, archie_truth, params_ds=None):
    """Per parameter: truth, prior / final mean and sd, bias in sd (z), contraction 1 - sd_post/sd_prior,
    and 'truth_in_90' (truth inside the final 5-95 % range). Only parameters with a stored ensemble."""
    rows = []
    for p in names:
        try:
            ev = parameter_evolution(p, dpp, params_ds)
        except KeyError:
            continue
        t = truth_of_parameter(p, scenario, soil_table, archie_truth)
        m0, s0 = np.nanmean(ev[0]), np.nanstd(ev[0], ddof=1)
        m1, s1 = np.nanmean(ev[-1]), np.nanstd(ev[-1], ddof=1)
        q = np.nanquantile(ev[-1], [0.05, 0.95])
        rows.append(dict(parameter=p, truth=t, prior_mean=m0, prior_sd=s0, final_mean=m1, final_sd=s1,
                         z_prior=(m0 - t) / s0 if t is not None and s0 > 0 else np.nan,
                         z_final=(m1 - t) / s1 if t is not None and s1 > 0 else np.nan,
                         err_prior=(m0 - t) if t is not None else np.nan,
                         err_final=(m1 - t) if t is not None else np.nan,
                         contraction=1 - s1 / s0 if s0 > 0 else np.nan,
                         truth_in_90=bool(t is not None and q[0] <= t <= q[1])))
    return pd.DataFrame(rows).set_index('parameter') if rows else pd.DataFrame()


# -----------------------------------------------------------------------------
# validation period (ES-MDA --n-val)
# -----------------------------------------------------------------------------
def val_boundary(meta_file, ert_t_h):
    """Time [h since irrigation] between the last assimilated and the first held-out survey, or None.

    Read from run_meta.json (esmda.n_train_surveys). Assumes the surveys of the run are the first ones of ``ert_t_h`` (sorted):
    a survey skipped by the forward test would shift the boundary by one survey."""
    import json
    try:
        n = int(json.load(open(meta_file))['esmda']['n_train_surveys'])
    except (OSError, KeyError, ValueError, TypeError):
        return None
    return 0.5 * (ert_t_h[n - 1] + ert_t_h[n]) if 0 < n < len(ert_t_h) else None
