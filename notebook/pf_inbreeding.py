# =============================================================================
# Filter inbreeding of a particle-filter run   (todo.md, section 5)
# =============================================================================
#   python pf_inbreeding.py simulations/SYN_NC_full_upd_pf_N32_s1_unbiased/<project>_states   # folder of cycle_*.npz
#   python pf_inbreeding.py <states_dir> --csv inbreeding.csv --plot inbreeding.png
#
# Inbreeding = the ensemble descends from a few particles: the PF resamples (copies) the heavy particles and
# drops the light ones, so after k cycles the members share ancestors. The resampling indices are not stored,
# but they can be recovered: with `use_enkf_update=False` and `pf_jitter_std_state=0` (nb7 settings) the
# analysed state of member j is a COPY of the pre-update state of its parent p(j)
#       analysis_c[:, j] == psi_c[:, p(j)]
# and member j of cycle c+1 is the forward run of analysis_c[:, j]. Chaining the parents gives, at each cycle,
# the founder (member of the first cycle) every member descends from.
#
# Reported per analysis cycle (CSV columns):
#   resampled         some member is not its own parent
#   n_unique_before   distinct pre-update states        (< N: clones that stayed identical, e.g. no perturbed parameter)
#   n_unique_after    distinct analysed states          (< N: the resampling duplicated particles)
#   n_parents         distinct parents                  (N - n_parents members were dropped)
#   max_offspring     largest family produced this cycle
#   n_founders        distinct founders left in the ensemble  (N at the start; 1 = full collapse)
#   founders_ess      1 / sum(share^2) of the founders  (effective number of founders)
#   spread_before / spread_after   mean over nodes of the std over members of psi (loss of spread by the analysis)
# Verdict: INBREEDING when the final n_founders <= N / 4 (override with --frac).
# Limits: if two pre-update states are bit-identical the parent is ambiguous (counted in `ties`; the lowest
# index is taken, `n_unique_*` do not depend on it). With `pf_jitter_std_state > 0` or `use_enkf_update=True`
# the copy is no longer exact: the nearest column is used and `match_err` shows how far it is.
# The genealogy itself is generic: da_diagnostics.pf (this script reads pyCATHY's StateStore chunks).
# =============================================================================
import argparse
import glob
import os
import re
import sys

import numpy as np
import pandas as pd

import project_paths as PP

PP.use_da_diagnostics()
from da_diagnostics import pf as _pf  # noqa: E402
from da_diagnostics.pf import n_unique_columns, parents_from_states as parents  # noqa: E402,F401


def load_cycles(states_dir):
    """[(cycle, psi[n_nodes, N], analysis[n_nodes, N], rejected[N], is_analysis)] from cycle_*.npz (StateStore chunks)."""
    files = sorted(glob.glob(os.path.join(states_dir, 'cycle_*.npz')),
                   key=lambda f: int(re.findall(r'cycle_(\d+)', f)[-1]))
    if not files:
        raise FileNotFoundError(f'no cycle_*.npz in {states_dir}')
    out = []
    for f in files:
        with np.load(f) as z:
            out.append((int(z['cycle']), z['psi'].astype(np.float64), z['analysis'].astype(np.float64),
                        z['rejected'], bool(z['is_analysis'])))
    return out


def genealogy(cycles, frac=0.25):
    """DataFrame, one row per cycle that has an analysis, and the verdict (da_diagnostics.pf.genealogy)."""
    return _pf.genealogy(cycles, frac)


def plot(df, n, path):
    return _pf.plot_genealogy(df, n, path)


def main(argv=None):
    ap = argparse.ArgumentParser(description='Particle-filter genealogy (inbreeding) from the cycle_*.npz state chunks')
    ap.add_argument('states_dir', help='folder with cycle_*.npz (<project>_states/)')
    ap.add_argument('--frac', type=float, default=0.25, help='INBREEDING if final founders <= frac x N (default .25)')
    ap.add_argument('--csv'); ap.add_argument('--plot')
    a = ap.parse_args(argv)
    df, v = genealogy(load_cycles(a.states_dir), a.frac)
    pd.set_option('display.width', 200)
    print(df.to_string(index=False, float_format=lambda x: f'{x:.4g}'))
    print(f"\nN = {v['nens']}   analysis cycles = {v['n_analysis_cycles']}   resampled at {v['resampled_cycles']}   "
          f"founders left = {v['final_founders']} (ESS {v['final_founders_ess']:.1f})   ->  "
          f"{'INBREEDING' if v['inbreeding'] else 'ok'}")
    if df.match_err.max() > 1e-5:
        print(f"note: analysed states are not exact copies (max distance {df.match_err.max():.2g}): jitter / EnKF update on")
    if a.csv: df.to_csv(a.csv, index=False)
    if a.plot: plot(df, v['nens'], a.plot)
    return 1 if v['inbreeding'] else 0


if __name__ == '__main__':
    sys.exit(main())
