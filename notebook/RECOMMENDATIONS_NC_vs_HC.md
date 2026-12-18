# Recommendation (rev. 2): ERT shows NC vs HC differences in soil properties and hydraulic behaviour

## 0. Revised premise (from you, 2026-12-08)
- The synthetic forward models need **different VGP** (retention/conductivity curves) for NC and HC to fit the SMC sensors.
- The **inverted ERT shows different infiltration dynamics** NC vs HC.

Consequences for the plan (this overrides the earlier ordering):
1. **The headline parameters are VGP (alpha, n, theta_s/theta_r if free) plus Ks, not Ks alone.** VGP is what the
   data-fit already tells apart; Ks was the weakest, collapsing parameter in all my runs. Update VGP **first**.
2. **Result 1 needs no DA:** ERT-only, model-free. Compare the inverted resistivity change (or Sw via Archie) inside
   the cube between NC and HC: front arrival time at 0.2/0.5/1.0 m, peak change, recession. This is your robust claim.
3. **Result 2 (parameters):** DA/smoother shows that the VGP posterior of HC differs from NC, with intervals, and that
   it matches the SMC-derived VGP (SMC is the independent check, not assimilated; or assimilated in one variant).
4. **Caution:** VGP and Ks trade off (both control wetting speed), and the SMC sensors constrain only a few points.
   Report the **joint posterior / correlation** of alpha, n, Ks, and a derived quantity (e.g. K(h) at the observed
   suction range or front speed) that is better identified than each parameter. Claim differences in that.
5. **Archie stays fixed**; evaluation only inside the cube (+0.25 m).

## 1. What I learned (unchanged, condensed)
- Spatial `ic` prior is needed (Sw RMSE 0.074 -> 0.031, N16, 1 seed).
- EnKF over-confident (coverage 0.11-0.16, N64, 3 seeds); Ks contracts 95-99 % at the first analysis and misses the truth.
- PF collapses to one particle by cycle ~14 (N64, 10 surveys).
- More parameters (VGP, Archie) did not repair the EnKF; skill vs open loop negative (definition unchecked).
- Consistent localised EnKF (`--loc-length`) calibrates Sw (0.85-0.93) but in-cube coverage only 0.54 (N16).
- HC: zone map lost (fixed, `restore_zone`); members still stall at DTMIN (cause unknown); HC truth to regenerate.
- Caveat: nearly all evidence is NC, 1-3 seeds; VGP-updating runs were not examined for identifiability.

## 2. Protocol
### Stage A - model-free ERT contrast (no DA; **script to write**, ~1 h)
From the ERT inversion (or the forward-model ERT) of both cases: Sw or resistivity-change time series averaged in the
cube, per depth; front arrival time, peak, recession. Add bootstrap/noise-realisation intervals (several 5 % noise
draws). Output: one figure NC vs HC. This supports "different hydraulic behaviour" independent of any filter.

### Stage B - identifiability of VGP and Ks (forward only; **script to write**, ~1 h)
Open-loop N=64 ensemble over VGP (alpha, n) and Ks priors, per case. For each parameter: regression slope of the
ERT-derived (and SMC) response vs parameter, vs 5 % noise. Also the **joint** sensitivity (PCA of the response) to
see which combinations are identified. Decide from this which parameters go to the filter.

### Stage C - HC forward model (**exists; needs your run**)
```bash
X='--ic-sigma 0.05 --ic-field-sigma 0.5 --ic-field-corr-len 1'
python run_study.py --cases HC --scenarios ic --da enkf --nens 8 --n-times 3 --seeds 1 --no-open-loop --extra "$X" --sim-dir ../simulations_hyp/hc_checkA
KS_PRIOR=lognormal python run_study.py --cases HC --scenarios ic_Ks_upd --da enkf --nens 8 --n-times 3 --seeds 1 --no-open-loop --extra "$X" --sim-dir ../simulations_hyp/hc_checkB
python synthetic_truth_ert.py --case HC --root ../ --noise-pct 5   # regenerate truth with the zone fix
```
Plus a **VGP-prior test**: centre each case's VGP prior on a *common* mid value (not the case-specific truth) so the
twin does not hand the filter the answer; this is the fair test of whether ERT separates NC from HC.

### Stage D - DA on VGP (+Ks), both cases (**scenario `ic_VGP_upd` may need adding; `ic_VGP_Ks_upd` exists**)
```bash
python run_hyp5.py --ic-prior spatial --case NC --nens 64 --n-times 10 --scenarios ic_VGP_Ks_upd \
  --variants loc1 locPinfl3 obserr10 --dry-run     # drop --dry-run to run; repeat with --case HC once stage C passes
```
Check `ic_VGP_upd` exists (`python run_all_hypotheses.py --list`); if not I add it (VGP only, Ks fixed) so VGP is not
confounded by Ks. 3 seeds, same seeds for both cases.

### Stage E - ES-MDA for parameters (**to implement**)
Sequential EnKF/PF collapse the parameters at the first analysis. Use ES-MDA (4-8 iterations, all surveys, VGP+Ks),
states from the forward model. This is the likely route to a usable posterior; I can implement it as a separate driver.

### Stage F - NC/HC contrast (**script to write after two finished runs**)
From `<run>_run.json` (`parameters.<p>.final_mean/final_sd`) and reduced states: per-parameter contrast
NC-HC (log10 for Ks, alpha), the derived K(h)/front-speed contrast, and Stage-A metrics with posterior spread.

## 3. Decision rules
| Claim | Pass if |
|---|---|
| Different dynamics from ERT | front arrival or cube-mean Sw differs > noise-realisation spread, every depth tested |
| VGP/hydraulic parameters differ | contrast > 2x pooled sd, correct sign, in every seed; posterior brackets the SMC-fit VGP in >=2/3 seeds |
| States credible in cube | in-cube Sw coverage 0.7-0.95, spread/RMSE 0.7-1.2 |
| Ks differs | only claim if stage B says Ks is identified; otherwise report the derived K(h) contrast |

## 4. Order
1. A and B (cheap, parallel) + C. 2. D on NC, then HC. 3. E if D collapses (expected). 4. F.
If B shows VGP is not separable from Ks, claim the derived hydraulic quantity, not individual parameters.

## 5. Unknown
- Whether ERT identifies VGP/Ks individually (B). - Why HC members stall (C). - `skill_vs_ol`, `NMRMSE` definitions.
- Local PF untested on the real twin. - Whether the HC/NC VGP difference you found survives with a common prior (C).
