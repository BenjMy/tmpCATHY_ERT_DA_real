# Recommendation: showing from ERT that the compacted (HC) and non-compacted (NC) soils differ

Goal: show that time-lapse ERT assimilated in CATHY identifies **parameters** (not only states) and reveals the
**difference in hydraulic behaviour** between NC and HC. Only the ERT cube matters (electrode block x,y 1.9-3.1 m,
z -1.2..0.1 m, 126 of 1936 nodes on the NC mesh). The HC compacted column is a 0.4 m band (zone 2, x 2.3-2.7 m) through
the middle of that cube.

Status of the evidence: everything below comes from my own runs and your N64 H3 study. Most runs are **one seed at N16**
(5 surveys) or **3 seeds at N64** (10 surveys, NC only). HC has never produced a finished DA run. Treat the numbers as
indicative; the stages at the end are meant to turn them into verdicts.

---------------------------------------------------------------------------------------------------------------------

## 1. What we learned (and how sure I am)

| # | Finding | Evidence | Confidence |
|---|---------|----------|------------|
| 1 | The per-layer `ic` prior is 100 % layer-constant offsets, so the ERT cube (6.5 % of nodes) moves the whole domain. A spatially correlated ic prior fixes this (Sw RMSE 0.074 -> 0.031, N16). | SVD of the prior; probe runs | high (1 seed) |
| 2 | The data are fitted to the noise floor but states and parameters are **not recovered**: the problem is weakly constrained. | misfit 0.014-0.023 (log10) vs noise 0.015; error outside the cube grew | medium |
| 3 | Plain EnKF is over-confident: 90 % coverage 0.11-0.16, spread/RMSE 0.10-0.14 on every H3 rung (N64, 3 seeds). | `summary_table.csv` | high (NC) |
| 4 | **Ks collapses at the first analysis** (contraction 95-99 %) and the truth lies outside the ensemble (EnKF N64: final Ks 2.63/1.72/1.32e-6, sd 2-6e-8, truth 2.1/2.3/1.5e-6). | `run.json` N64; N16 plain/localised/inflated/jittered EnKF | high |
| 5 | The PF keeps parameter spread longer but then **collapses to one particle** (N64, 10 surveys: spread exactly 0 after cycle ~14). Its "coverage 0.64" at `full_upd` is partly this artefact. | reduced states N64 | high (1 seed) |
| 6 | Updating more parameters (Ks, VGP, Archie) does **not** repair the EnKF; the PF's calibration improves with more parameters but accuracy does not (CRPS 0.035-0.048 everywhere). | H3 ladder | medium |
| 7 | Skill versus the open loop is negative on every rung (if skill = 1 - CRPS_DA/CRPS_OL; **definition not checked**). No configuration beats the open loop inside the cube or at 0.5-1 m. | H3 + trend figure | medium |
| 8 | pyCATHY's localised EnKF tapers only P_xo and blows up with ~4600 ERT data. The consistent version (P_xo **and** P_oo tapered, `--loc-length`) works: Sw coverage 0.85-0.93 (N16, 3-5 surveys). In-cube coverage was only 0.54. | `ert_localisation.py` | medium |
| 9 | Parameter inflation (x3) and parameter jitter (2e-7) did not rescue Ks. State jitter made the PF worse. | N16 runs | medium (1 seed) |
| 10 | HC: the zone map was lost (`run_preprocessor` resets `prepro/zone` to 1s). Fixed in `model_config.restore_zone`. HC then fails differently: CATHY members stall with the time step at `DTMIN = 1e-3 s`. Cause not found. The HC truth must be regenerated. | N8 log, member `mbeconv` | high for the symptom |

## 2. What this means for your goal

1. **Sequential state+parameter filtering (EnKF or PF) is the wrong tool for parameter identification here.** Ks collapses
   in one analysis and the truth is outside the ensemble. Another variant of the same filter will most likely not fix this.
2. **A parameter claim needs identifiability first.** Before more DA runs, check that ERT data change measurably when Ks
   changes (forward ensemble only, cheap). If they do not, no filter can recover Ks, and the honest claim is
   "different hydraulic **behaviour**" (wetting-front timing, Sw dynamics in the cube), not "different Ks".
3. **Compare NC and HC through contrasts with uncertainty, not through absolute parameters.** The deliverable is a
   statement like "Ks(compacted)/Ks(matrix) = x, 90 % interval [a, b], does not contain 1, in every seed".
4. **Ignore the outside, but evaluate it correctly.** Score everything inside the cube (+0.25 m margin). Hydraulic
   parameters are still domain-wide (a layer Ks applies everywhere), so keep the full mesh for the flow and do not
   shrink the CATHY domain unless the boundary conditions stay consistent.
5. **Archie (a, m, n): do not update them for this goal.** They are petrophysical nuisance parameters that trade off with
   Sw and Ks. In the twin the truth Archie equals the prior, so updating them only adds degrees of freedom. Keep them
   fixed (or perturbed and not updated) in the first demonstration.
6. **VGP: add them only after Ks alone is identifiable.** VG alpha and n control the retention curve and therefore
   the wetting dynamics ERT sees. They are the next candidates, not the first.

## 3. Recommended protocol

### Stage 0 - identifiability (forward only; **script to write**)
Run an open-loop ensemble (N = 64) with perturbed Ks (and ic), NC and HC separately, with the ERT forward model.
Compute, per Ks group, the correlation / regression slope of the log10 apparent-resistivity change on log10 Ks, and
compare the induced data change with the 5 % noise. If the signal-to-noise is below 1 for a group, that group cannot
be recovered. This gives the achievable contraction before any filter runs. *I can write this script (about 1 h).*

### Stage 1 - NC, cube-only metrics, localised EnKF (**exists**)
Replace the plain filter by the consistent localised one and judge it by the cube only.
```bash
cd notebook   # PYTHONPATH as in README section 0
python run_hyp5.py --ic-prior spatial --case NC --nens 64 --n-times 10 --scenarios ic_Ks_upd \
  --variants baseline loc1 locPinfl3 locPjit2e7 loc05 --dry-run        # preview; drop --dry-run to run
python summarise_hyp5.py --study N64_n10_icf1; python plot_hyp5.py --study N64_n10_icf1
```
(`--study` takes the folder tag; add `--nens 64 --n-times 10 --ic-prior spatial` if it is not found.) Variant names
come from `hyp_specs.py`; check them with `python run_all_hypotheses.py --list`.

### Stage 2 - what ERT error to assume (**exists**)
Model/representation error makes the 5 % noise too small and drives the over-confidence. Test an inflated error:
```bash
python run_hyp5.py --ic-prior spatial --case NC --nens 64 --n-times 10 --scenarios ic_Ks_upd --variants obserr10 obserr25
```

### Stage 3 - parameters as a smoother (**to implement**)
Replace the sequential parameter update by **ES-MDA** (iterative ensemble smoother, 4-8 iterations, inflated error
alpha_i, sum 1/alpha_i = 1) over all surveys at once, on the Ks (and later VGP) only, with the states left to the
forward model. Reasons: no collapse at the first analysis, all 23 surveys are used jointly, and the result is a
posterior over parameters, which is what you want to show. Cost: 4-8 x (N forward runs); at N64 a 10-survey run takes
about 15 min here, so a full ES-MDA is a few hours. *Not in pyCATHY or this framework yet; I can implement it as a
separate driver.*

### Stage 4 - HC forward model (**exists, needs your test**)
```bash
X='--ic-sigma 0.05 --ic-field-sigma 0.5 --ic-field-corr-len 1'
# A: no Ks perturbation. Does the HC model itself run?
python run_study.py --cases HC --scenarios ic --da enkf --nens 8 --n-times 3 --seeds 1 --no-open-loop --extra "$X" --sim-dir ../simulations_hyp/hc_checkA
# B: log-normal Ks prior (no near-zero draws; untested option)
KS_PRIOR=lognormal python run_study.py --cases HC --scenarios ic_Ks_upd --da enkf --nens 8 --n-times 3 --seeds 1 --no-open-loop --extra "$X" --sim-dir ../simulations_hyp/hc_checkB
```
- A fails: the HC model or its initial conditions are the problem.
- A passes, B passes: the normal Ks prior (sd = mean, down to 1.5e-8) is the cause.
- Only A passes: send the rejections file and the `output/mbeconv` tails again.
Also regenerate the HC truth with the fixed code: `python synthetic_truth_ert.py --case HC --root ../ --noise-pct 5`.
`SOLVER` in `model_config.py` has `DTMIN = 1e-3` s: members that stall sit exactly on it. Raising it (for example 1e-2)
makes a bad member fail fast instead of crawling for hours, at the price of rejecting it.

### Stage 5 - the NC / HC comparison (**exists after stage 4; the contrast script is to write**)
Same settings, same surveys, same seeds for both cases. The posterior of every Ks is in `<run>_run.json`
(`parameters.<Ks>.final_mean`, `final_sd`). Compute for the layers inside the cube:
- the contrast `log10 Ks_HC - log10 Ks_NC` per layer group (NC has Ks0-2; HC has Ks0-2 plus Ks3 for the band),
- the HC band against its neighbours: `log10 Ks3 - log10 Ks0`,
- the difference in wetting-front arrival time at 0.2 / 0.5 m depth inside the cube (from the reduced states).
*I can write this script (about 1 h) once two finished runs exist.*

## 4. Decision rules (agree these before running)

| Claim | Pass if |
|-------|---------|
| States are credible in the cube | Sw coverage 0.7-0.95 and spread/RMSE 0.7-1.2 in the cube, in at least 2 of 3 seeds |
| A parameter is identified | truth inside the 90 % interval in at least 2 of 3 seeds **and** contraction below ~90 % (not a collapsed point) |
| NC and HC differ in Ks | the contrast exceeds 2 x pooled sd with the correct sign in **every** seed |
| Hydraulic behaviour differs | front arrival time or cube-mean Sw differs by more than the ensemble spread, in both cases, in every seed |

If stage 0 shows Ks is not identifiable from ERT, only the last row is available, and the paper should say so.

## 5. Order of work

1. Stage 0 (identifiability) and stage 4 (HC test A/B) in parallel; both are cheap.
2. Stage 1 and 2 on NC (about 1-2 days on the workstation, 3 seeds).
3. Stage 3 (ES-MDA), because stage 1-2 are unlikely to fix the Ks collapse (finding 4, 9).
4. Stage 5 on both cases with the best configuration.

## 6. What is not known

- Whether ERT constrains Ks at all in the first 5-10 surveys (stage 0 answers it).
- Why the HC members stall (stage 4).
- The definition of `skill_vs_ol` and the normalisation of `NMRMSE` in `df_performance` (not checked in code).
- Whether the local particle filter (`--da pf --loc-length`) helps: it passed its unit tests but never ran on the real twin.
- Everything about HC is untested beyond the model build.
