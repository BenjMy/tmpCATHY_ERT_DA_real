# Unbiased-prior calibration and filter-collapse study (NC, synthetic twin)

Goal: find out whether the DA ensembles are calibrated when the prior is centred on the truth, and which
setting stops the collapse ("filter inbreeding") of states and parameters. One change at a time, 3 seeds,
decisions on the mean over seeds.

Calibrated means:

| What | Score | Target | File |
|---|---|---|---|
| States | `sw_all_coverage` (5-95 % band) | 0.9 (N-1)/(N+1) for a perfect ensemble: N16 0.79, N32 0.85, N64 0.87 | `summary.csv` |
| States, DA runs | `sw_all_spread_skill` (spread / RMSE) | about 1 | `summary.csv` |
| States, open loop (`*_ol`) | `sw_all_coverage_ol`, `sw_all_spread_skill_ol` | coverage at or above its nominal; spread/RMSE about sqrt(N) (the truth is the prior centre, not a draw: only the sampling noise of the ensemble mean is left; measured N16: 0.953 and 3.76 vs 4.0) | `summary.csv` |
| States | `sw_all_skill_vs_ol` (1 - RMSE / RMSE_ol) | > 0 | `summary.csv` |
| Parameters | `mean_contraction` | clearly below 1 | `parameters_summary.csv` |
| Parameters | `frac_truth_in_90` | clearly above 0 | `parameters_summary.csv` |

---

## 0. Conventions and setup (once per shell)

- Run everything from `notebook/`.
- Use the patched pyCATHY (the clone recorded in the run manifests), not the installed package:
  ```bash
  export PYTHONPATH=../../pycathy_wrapper        # folder that contains pyCATHY/
  python -c "import pyCATHY,os;print(pyCATHY.__file__)"
  grep -rl compact_states "$(python -c 'import pyCATHY,os;print(os.path.dirname(pyCATHY.__file__))')" | head -3   # must print files
  python project_paths.py                          # resolved folders
  ```
  Permanent alternative: `[code].pycathy = "../pycathy_wrapper"` in `data_path.toml`.
- Run names: `SYN_<CASE>_<scenario>_<enkf|pf>_N<nens>_s<seed>[_noDA][_unbiased][_n10]`.
  - `n10` = only the first 10 ERT surveys (`--n-times 10`, default of `run_study.py`). Do not compare with full runs (`--full`).
  - `icLayer` = initial-condition prior centred per layer on `ic_true` (correct, default). `icScalar` = one scalar for all layers (`--ic-prior-mean -1.5`), an offset prior: do not use it for the unbiased check.
- Run names do not encode `--extra` or `KS_PRIOR`: give every variant its own `--sim-dir`.
- Only compare runs made with the same prior, N, seed set and code (`python run_manifest.py compare <run_a> <run_b>`).
- Status of runs: `python run_registry.py list --case NC` (`--status failed` for the failures).

---

## 1. Is the unbiased prior really centred? (no CATHY run)

```bash
python prior_bias_check.py
python mean_offset_budget.py --n 16 32 64 --n-eff 12 2
```

Result already obtained (NC): 0 of 18 entries off-centre by more than 0.2 sigma (largest 0.056 sigma), measured on the scale the filter works on (log for Ks). The Ks mean is x1.29 in physical units but the geometric mean is 0.98: harmless for a log-scale filter. The nonlinearity of sw(psi) adds +0.13 to +0.19 sigma_sw. Noise floor of the ensemble mean (95 % bound): N=16 0.49, N=32 0.35, N=64 0.24 sigma; with 2 founders left 1.39 sigma. An offset below about 0.35 sigma in one N=32 run is sampling noise.

Decision: passed, so a collapse in an unbiased run is the filter or the ensemble size, not the prior offset.

---

## 2. Unbiased `ic` baseline (open loop, EnKF, PF)

`ic` has no parameter to update (`n_par` = 0): the spread comes only from the initial-condition perturbation.

```bash
python run_study.py --prior-bias none --scenarios ic --nens 32 --seeds 1 --dry-run   # preview
python run_study.py --prior-bias none --scenarios ic --nens 32 --seeds 1             # 3 runs, about 20 min
python run_study.py --prior-bias none --scenarios ic --nens 32 --seeds 1 2 3         # adds seeds 2 and 3, seed 1 is skipped
```

`run_study.py` scores the runs at the end. If it fails to load states, check section 0 (`PYTHONPATH`).
Read `<sim-dir>/figures_nb8/NC/summary.csv`; the open-loop curves are in `<run>_metrics.png`.

Gate:
- Open-loop coverage far below its nominal (for example about 0.02): the prior spread itself is too small. Fix the prior sigma first; no filter setting will help.
- Open loop fine, DA coverage collapses: continue with sections 3 and 4.

---

## 3. Diagnose collapse on runs that already exist (no new simulation)

Unbiased runs in `../simulations`: `SYN_NC_full_upd_pf_N32_s1_unbiased_icLayer_n10` (+ EnKF `noDA`), `SYN_NC_full_upd_pf_N32_s1_unbiased_icScalar_n10` (+ EnKF `noDA`). Ignore the failed `..._unbiased__icLayer` and the N2 `nopert` debug run.

```bash
python diag_pf_run.py SYN_NC_full_upd_pf_N32_s1_unbiased_icLayer_n10            # or pass the run folder
python diag_pf_run.py SYN_NC_full_upd_pf_N32_s1_unbiased_icScalar_n10 --compare SYN_NC_full_upd_pf_N32_s1_unbiased_icLayer_n10
python pf_inbreeding.py ../simulations/<run>/<run>_states --csv inbreeding.csv --plot inbreeding.png
```

Read: `n_founders` (INBREEDING when at the end <= N/4), `founders_ess`, `n_unique_after`, spread lost per cycle, rejected members that stay NaN (`<run>_rejections.json`, `<run>_issues.log`), degenerate weights, parameters that end far from the truth.
Known cause (todo.md 5.2): with `pf_resample_threshold=1.0` and no state jitter the PF resamples at every analysis; N=32 leaves about 2 founders after 22 cycles.

Score the existing runs:
```bash
python plots_synthetic.py --case NC --sim-dir ../simulations --out ../simulations/figures_nb8/NC
```
`rc=1` is normal while failed runs exist; read the `status per run` block of `logs/diagnostics_NC.log`.

---

## 4. Remedies, one at a time

Test scenario: unbiased `ic_Ks_upd`, N=32, seeds 1 2 3. First the baseline, then each variant in its own folder (each variant reruns its open loop):

```bash
B="--prior-bias none --scenarios ic_Ks_upd --seeds 1 2 3"
python run_study.py $B --nens 32 --sim-dir ../simulations_base
python run_study.py $B --nens 64 --sim-dir ../simulations_N64
python run_study.py $B --nens 32 --da pf   --extra "--pf-jitter-std-state 0.01" --sim-dir ../simulations_jitter
python run_study.py $B --nens 32 --da enkf --extra "--inflation 1.3"            --sim-dir ../simulations_infl13
```

Later, only after the earlier ones are read:
- `--da pf --extra "--pf-resample-threshold 0.5"`: first verify in pyCATHY `pf.py` that the weights are carried between cycles when not resampling (open item in todo.md 5.2).
- `--extra "--obs-err 10"`: flattens the weights but deliberately mismatches the 5 % noise of the truth; last resort and report it as such.
- Log-normal Ks prior: `KS_PRIOR=lognormal KS_SIGMA_LOG=0.5 python run_study.py ...` (the variable must also be set for `--stage diag`).

`--stage diag` needs the same `--scenarios --nens --seeds --da --prior-bias` and `--sim-dir` as the simulations.

Compare the variants:
```python
import pandas as pd
dirs = ['simulations_base', 'simulations_N64', 'simulations_jitter', 'simulations_infl13']
rd = lambda d, f: pd.read_csv(f'../{d}/figures_nb8/NC/{f}')
s = pd.concat({d: rd(d, 'summary.csv') for d in dirs}, names=['variant']).reset_index(level=0)
p = pd.concat({d: rd(d, 'parameters_summary.csv') for d in dirs}, names=['variant']).reset_index(level=0)
m = s.merge(p[['variant', 'run', 'mean_contraction', 'frac_truth_in_90']], on=['variant', 'run'], how='left')
cols = ['sw_all_coverage', 'sw_all_spread_skill', 'sw_all_crps', 'sw_all_skill_vs_ol', 'mean_contraction', 'frac_truth_in_90']
print(m.groupby(['variant', 'da'])[cols].agg(['mean', 'std']).round(3).to_string())
```
(`ic` has no parameters, hence `how='left'`.)

---

## 5. Decide

Use the mean over the 3 seeds and compare differences with the seed-to-seed std and the noise floor of section 1. A setting is kept only if, against the baseline:
- coverage and spread/RMSE move towards their targets (coverage: the nominal of your N, see the table at the top; spread/RMSE: 1),
- `frac_truth_in_90` rises above 0 and `mean_contraction` falls clearly below 1,
- `sw_all_skill_vs_ol` does not get worse.

Figures: `compare_boxplot_NC.png` (seeds), `compare_heatmap_NC.png`, `compare_params_NC.png`, `<run>_params.png` (per parameter).

---

## 6. Climb the scenario ladder with the best setting

`ic` -> `ic_Ks_upd` -> `ic_VGP_Ks_upd` -> `full_upd`, unbiased prior, 3 seeds each:
```bash
python run_study.py --prior-bias none --scenarios ic ic_Ks_upd ic_VGP_Ks_upd full_upd --nens 32 --seeds 1 2 3 \
  --extra "<best settings from section 4>" --sim-dir ../simulations_best
```
Stop at the first rung where calibration breaks: that parameter group is the cause. Use `<run>_params.png` and `diag_pf_run.py` on that rung.

---

## 7. Only then

- Biased prior (bias-correction ability, not calibration): same commands without `--prior-bias none`. Expect low state coverage there by construction when the truth is several prior sigma away.
- HC case: all 13 HC runs in the registry failed. Start small: `python run_study.py --cases HC --scenarios ic --nens 8 --dry-run`, then run it, and read the failure in `study_report.json` and `<run>_rejections.json` if it fails again.
- Full surveys instead of `n10`: `--full` (all 23 surveys, N=100 by default; set `--nens` explicitly).

---

## Pitfalls

- Single seed = one noisy draw. Never rank settings on one seed.
- Do not mix runs from different priors (normal vs log-normal Ks), commits or `n10` vs full in one ranking.
- ES-MDA states are the posterior forward run: scores are not like for like with EnKF/PF (`states_kind` in `summary.csv`).
- A run that did not finish is skipped by the scoring and reported; check `python run_registry.py list --status failed`.
- Work in the env that imports the patched pyCATHY (`(pg)` vs `(base)`); the SciPy/NumPy version warning is harmless in `prior_bias_check.py` but may not be elsewhere.

---

## Hypothesis scripts (automate sections 1 to 6)

One script triple per hypothesis, each independent. No path is ever needed: results go to `<simulations>_hyp/` (from `data_path.toml`), and `summarise` / `plot` read the last study.

| Hyp | Question | Run | Read | Plot |
|---|---|---|---|---|
| H1 | Unbiased prior centred? Open loop calibrated? | `run_hyp1.py` | `summarise_hyp1.py` | `plot_hyp1.py` |
| H2 | EnKF vs PF | `run_hyp2.py` | `summarise_hyp2.py` | `plot_hyp2.py` |
| H3 | Scenario ladder `ic` > `ic_Ks_upd` > `ic_VGP_Ks_upd` > `full_upd`: first rung that clearly loses calibration | `run_hyp3.py` | `summarise_hyp3.py` | `plot_hyp3.py` |
| H4 | Initial-condition prior: per layer group vs one scalar (`--ic-prior-mean -1.5`) | `run_hyp4.py` | `summarise_hyp4.py` | `plot_hyp4.py` |
| H5 | Collapse remedies (N x2, EnKF inflation, PF jitter) | `run_hyp5.py` | `summarise_hyp5.py` | `plot_hyp5.py` |

```bash
python run_all_hypotheses.py --list                  # hypotheses, variants
python run_hyp2.py --dry-run                         # run names, finished or not, estimated minutes; creates nothing
python run_hyp1.py --preset quick                    # first look: N16, 5 surveys, seed 1 (indicative only)
python run_hyp2.py                                   # standard: N32, 10 surveys, seeds 1 2 3
python run_hyp2.py --preset full --nens 64           # all surveys, N64
python run_hyp2.py --seeds 1 2 3 4 5                 # finished seeds are skipped
python summarise_hyp2.py                             # verdict + mean +- std per group; writes report.md, verdict.json, summary_table.csv
python plot_hyp2.py                                  # figures (one point per seed, bar = mean, dashed = target)
python summarise_hyp2.py --nens 64 --full            # another study than the last one (tag N64_full)
python run_all_hypotheses.py --only 1 2 5 --dry-run  # several in turn
```

- `--stage runs` = simulations and scoring only, `--stage report` = summarise and plot only (no simulation).
- A study is `N<nens>_n<surveys>` (or `_full`); another N or number of surveys never mixes with an earlier one.
- Verdicts use the per-seed difference: BETTER / WORSE only with >= 3 seeds, the same sign in every seed and a mean larger than the seed-to-seed std; otherwise INCONCLUSIVE. Coverage-based verdicts (H3, H5) also need a change of at least 0.05 (`min_coverage_effect`): a consistent but negligible difference is not a finding. Thresholds of H1 are in `THRESH` (`hyp_specs.py`).
- The H5 variant `resample05` (PF resample threshold) is skipped unless `--include-unverified` (see todo.md 5.2).
- Failed runs are listed in the report, never dropped silently.
- H4 only compares what `da_ert_synthetic.py` exposes: per layer group and one scalar. Material, uniform and water-table height are not exposed (a water-table initial condition needs new code), so they are not written.
- Not written yet: H6 (data information) and later. Add a class in `hyp_specs.py` (a subclass of a `da_diagnostics.hypotheses` template when one fits: `Pairwise`, `VsBaseline`, `Ladder`), register it in `HYPS`, copy the three one-line scripts.
- Coverage targets depend on N (`cov_target` column, dashed lines in the figures): a perfect ensemble of N members covers 0.9 (N-1)/(N+1) with its 5-95 % band, not 0.9. Checked by scoring ensembles of known spread built around the real truth in `data/3d/synthetic/NC/truth_NC.pkl` (coverage within 0.02 of theory for N = 16, 32, 64; narrow, wide and biased ensembles are flagged).
- Tests: `pytest tests/test_hyp_framework.py` (no CATHY needed; scored studies are faked).

## Spatial initial-condition prior (finding: layer-constant `ic` ties the whole domain to the ERT block)

With the per-layer `ic` prior every node of a layer is perfectly correlated, so the ERT block (6.5 % of the nodes) moves the whole domain; the error outside the block grew (resistivity error 0.16 log10 beyond 1 m at the 5th analysis) while the block itself stayed at noise level. A correlated random field added to each member's initial head removes that (`ic_field.py`):

```bash
python run_hyp4.py --preset quick                      # H4 now also compares 'spatial' vs 'layer'
python run_hyp5.py --ic-prior spatial --scenarios ic   # any hypothesis on the spatial prior (--ic-corr-len 1.0 m default)
```

`--ic-prior spatial` writes to a separate study folder (`..._icf<L>`), so it never mixes with the layer studies. H5 defaults to `ic_Ks_upd`; add `--scenarios ic` for the unbiased `ic` runs. The spatial prior stops the damage outside the block but the EnKF is still over-confident (coverage about 0.05–0.10, one seed): test inflation and PF jitter on it.


## All commands to check (copy-paste, from `notebook/`, environment `pg`)

Everything below is cumulative: the earlier sections explain why, this one lists what to run. Times are per run on a workstation (about 5-10 min at N16-N32 with 10 surveys); about 30 min per N16 / 5-survey run on a 2-core container.

### 0. Setup and unit tests (minutes)

```bash
python project_paths.py                                  # folders; [code].pycathy empty = installed patched pyCATHY
grep -rl compact_states "$(python -c 'import pyCATHY,os;print(os.path.dirname(pyCATHY.__file__))')" | head -2   # must print files
python -m pytest tests/test_hyp_framework.py tests/test_ic_field.py -q                         # 32 + 3 tests
python run_all_hypotheses.py --list                      # H1..H5
```

### 1. First look: one run each, N16, 5 surveys, 1 seed (indicative only)

```bash
python run_hyp1.py --preset quick                        # is the unbiased open loop centred / wide enough?
python summarise_hyp1.py; python plot_hyp1.py
```

### 2. Diagnose where the update goes (no simulation, reads finished runs)

```bash
# change of the ensemble mean and resistivity error by distance from the ERT block
python diag_update_locality.py ../simulations_hyp/<study>/.../<run>_states.nc [more .nc]
```
Per-layer prior: the change does not decay with distance and the resistivity error (log10) grows from about 0.015 to 0.16 beyond 1 m. Spatial prior: flat, about 0.035-0.04.

### 3. The two priors (H4) and every hypothesis on the spatial prior

```bash
python run_hyp4.py --preset quick                                            # layer vs scalar vs spatial
python run_hyp2.py --ic-prior spatial --scenarios ic --preset quick         # EnKF vs PF
python run_hyp3.py --ic-prior spatial                                        # scenario ladder (ic, +Ks, +VGP, full)
```
`--ic-prior spatial` uses its own study folder (`..._icf1`); `--ic-corr-len 0.5` for a shorter correlation length.

### 4. Remedies of the collapse (H5), staged. Always `--dry-run` first

```bash
python run_hyp5.py --ic-prior spatial --scenarios ic --dry-run
python run_hyp5.py --ic-prior spatial --scenarios ic --variants baseline infl2 jitter03          # stage 1 (3 seeds, N32, 10 surveys)
python run_hyp5.py --ic-prior spatial --scenarios ic --variants jitter10 obserr10 obserr25       # stage 2
python run_hyp5.py --ic-prior spatial --scenarios ic --variants N2x infl13 jitter                # stage 3 (optional)
python summarise_hyp5.py --ic-prior spatial;  python plot_hyp5.py --ic-prior spatial
```
Quick version (about 1 h on a workstation): add `--preset quick`. Variant names: baseline, N2x, infl13, jitter, infl2, jitter03, jitter10, obserr10, obserr25 (resample05 needs `--include-unverified`).

### 5. Single runs without the framework (same flags)

```bash
B=../simulations_hyp/probe
python run_study.py --cases NC --scenarios ic --da enkf --seeds 1 --nens 16 --prior-bias none --n-times 5 --sim-dir $B/spatial \
  --extra '--ic-sigma 0.05 --ic-field-sigma 0.5 --ic-field-corr-len 1'          # spatial ic prior
python run_study.py ... --extra '--obs-err 15'                                  # observation error [%] (data noise is 5)
python run_study.py ... --extra '--inflation 2.0'                               # EnKF inflation
python run_study.py ... --da pf --extra '--pf-jitter-std-state 0.03'            # PF jitter
```

### 6. Reading the results

```bash
python run_registry.py list                  # what finished; a stale 'started'/'running' row = a run that was killed, rerun it
python run_manifest.py compare ...           # settings that differ between runs
```
Targets: coverage near 0.9 (0.9*(N-1)/(N+1) for N members), spread/RMSE near 1, skill vs open loop above 0, error outside the ERT block not above the open loop. Only 3 or more seeds with the same sign give a BETTER/WORSE verdict.

### Findings so far (one seed, N16 unless said; indicative)

| Question | Result |
|---|---|
| Why does the update damage the unobserved domain? | The per-layer ic prior is 100 % layer-constant offsets: the ERT block (6.5 % of the nodes) moves the whole domain. |
| Spatial ic prior | Error outside the block 0.076 -> 0.030; resistivity error no longer grows with distance. |
| Larger observation error x3, N x2, inflation 1.3 | No effect on the collapse. |
| PF state jitter 0.01 (spatial prior) | Coverage 0.25 -> 0.49, spread/RMSE 0.47 -> 0.76, still below nominal. |
| Still open | Coverage of the EnKF stays at 0.05-0.10: stronger remedies (H5 stage 1-2) and 3 seeds. |

### Covariance localisation (`--loc-length`): consistent taper, works

`ert_localisation.py` builds Gaspari-Cohn weights between every node and each quadrupole centroid (`python da_ert_synthetic.py ... --loc-length 1.0`; H5 variants `loc1`, `loc05`). pyCATHY's own `enkf_analysis_localized_with_inflation` tapers only the state-observation covariance: with about 4600 ERT data and N = 16 the increments blow up (3-survey test: 8-11 m in the block, spread x2.7, data misfit 0.043 -> 0.12; a toy with the same structure reproduces it). `--loc-length` therefore uses `ert_localisation.enkf_localized_consistent` (registered in pyCATHY at start), which tapers the observation-observation covariance with the same weights; parameters stay global.

Real check (spatial prior, N16, seed 1, first 3 surveys, L = 1 m, no open loop; Sw scores over the same period):

| | plain spatial prior | consistent localisation |
|---|---|---|
| update beyond 2 L from the block | same as inside (about 0.12 m) | 0.000 m |
| data misfit / data-space spread, cycle 2 | about 0.02 / 0.003 | 0.023 / 0.022 |
| coverage, all nodes (nominal 0.9) | 0.29 | 0.93 |
| coverage in the block | 0.29 | 0.54 |
| RMSE all nodes / in block | 0.029 / 0.036 | 0.037 / 0.033 |
| spread/RMSE (ideal 1) | 0.62 | 2.05 (outside: the unupdated prior, wide) |

Localisation fixes the calibration and the data-space collapse; it does not improve the unobserved region (there it is the prior). One seed: repeat with 3 seeds (`run_hyp5.py --ic-prior spatial --scenarios ic --variants baseline loc1 loc05`).
