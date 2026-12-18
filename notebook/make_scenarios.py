# =============================================================================
# Generator of the DA scenarios of the synthetic twin experiment (NC and HC)
# =============================================================================
# python make_scenarios.py [--out scenarios_twin.toml] [--kz-ratio] [--no-bias]
#
# Replaces make_scenario_nc_ert.py. One TOML, [scenario.<CASE>_<name>], read by nb7.
#
# Controls (pyCATHY, patch pycathy_twin_fixes.patch):
#   NC : 'material'      -> 3 groups (A 0-5, B 6-8, C 9-14), written in the single zone
#   HC : 'zone_material' -> [zone, [layers]] groups: zone 1 A/B/C + zone 2 A (compacted band).
#        zone 2 below layer 5 is NOT controlled (nb2 leaves it at the library default,
#        model_config 'zone2_fill_below' = False); 'material' would overwrite the band with zone 1.
#
# Prior = the biased model of model_config.biased_overrides (Ks x5, SATCELL x1.3, n -0.08,
# thetar +0.01) unless --no-bias (prior centred on the truth: reference case).
# Sigmas are PHYSICAL (as nb5); bounds are physical. Ks: log transform, sigma = nominal.
#   TODO verify on a first run that the log-transformed Ks ensemble spans ~1 decade.
#
# Ks anisotropy ("c-lite", library): PERMZ = Ks x base kz/kx of each row, so HC keeps 0.017
# in the band. --kz-ratio adds scenarios with a Kz_ratio parameter: EXTENSION, NOT implemented in
# the library yet (the validator will reject the name) -- kept here so it can be switched on later.
#
# FIXME (as before): VGP drawn independently (Botto et al. 2018 joint draw not implemented).
# =============================================================================
import argparse
import os

import numpy as np

import model_config as mc

LAYERS = mc.MATERIAL_LAYERS_0                       # {'A': range, 'B': ..., 'C': ...}
PRIOR = {                                           # sigma (cv: relative, sd: absolute), bounds
    "SATCELL_VG": dict(cv=0.25, bounds=(0.10, 2.00), col="VGPSATCELL"),
    "n_VG":       dict(cv=0.05, bounds=(1.05, 2.50), col="VGNCELL"),
    "thetar_VG":  dict(sd=0.02, bounds=(0.00, 0.15), col="VGRMCCELL"),
    "Ks":         dict(cv=1.00, bounds=None,         col="PERMX"),       # bounds from nominal
}
ARCHIE = dict(a_Archie=(0.3, 0.1, (0.05, 2.5)), m_Archie=(1.7, 0.15, (1.3, 3.0)),
              n_Archie=(1.7, 0.15, (1.3, 3.0)))     # (nominal, sigma, bounds) = nb5
IC_SIGMA, IC_BOUNDS = 0.5, (-5.0, -0.05)            # ic: one value per depth range (ic_groups), prior mean = ic_true
# Ks prior. 'lognormal' (KS_PRIOR=lognormal): Ks = nominal * exp(N(0, KS_SIGMA_LOG^2)), sigma in natural-log units (0.5 = x1.65 at 1 sigma,
# x2.7 at 2 sigma, ~0.43 decade at 2 sigma): centred on the nominal in log space, always positive, no clipping.
# 'normal100' (default, unchanged): physical Gaussian with sd = 100 % of the nominal, clipped at nominal/100: ~16 % of the draws
# are negative and pile up at the lower bound (heavy-tailed prior, collapsed first updates in the N=32 run).
KS_PRIOR = os.environ.get("KS_PRIOR", "normal100")      # set KS_PRIOR=lognormal for the log-normal prior (untested)
KS_SIGMA_LOG = float(os.environ.get("KS_SIGMA_LOG", "0.5"))
VGP = ["SATCELL_VG", "n_VG", "thetar_VG"]
ZONE_TIE = os.environ.get("ZONE_TIE", "1") != "0"      # HC: tie zone-2 rows below the band to the zone-1 B / C groups
KS_MERGE = os.environ.get("KS_MERGE", "")          # "AB": merge soil materials A and B in one parameter group (fewer, better-identified parameters)


def groups(case):
    """(control, key, list of groups) ; a group is a list of layers (NC) or [zone, layers] (HC)."""
    mats = [list(LAYERS[m]) for m in "ABC"]
    band = list(mats[0])                                  # compacted band (HC zone 2) keeps material A only
    if KS_MERGE == "AB":                                  # one group for materials A+B (0-0.36 m); default: unchanged
        mats = [mats[0] + mats[1], mats[2]]
    if case == "NC":
        return "material", "material_layers", mats
    # zone 2 below the band (model_config 'zone2_fill_below') is a copy of zone 1 B and C in the truth: tie those rows to
    # the zone-1 groups ([[1, 2], layers]) so the whole column follows the estimate. ZONE_TIE=0: leave them untouched.
    tie = ZONE_TIE and bool(mc.get_case(case).get("zone2_fill_below"))
    zgroups = []
    for layers in mats:
        in_band = bool(set(layers) & set(band))          # layers of the band (A): zone 2 has its own group there
        zgroups.append([[1, 2] if (tie and not in_band) else 1, layers])
    return "zone_material", "zone_material_layers", zgroups + [[2, band]]


def ic_groups():
    """0-based layers of each depth range of the initial condition (mc.IC_RANGES), by the mid-depth rule of
    meshtools.map_param_to_layers (first range containing the mid-depth). Not the soil materials: layer 9
    (0.36-0.44 m) is material C but belongs to the second ic range."""
    bot = np.cumsum(mc.ZR_THICK)
    mid = (bot - np.asarray(mc.ZR_THICK) / 2.0)
    out = [[] for _ in mc.IC_RANGES]
    for i, m in enumerate(mid):
        for g, (lo, hi) in enumerate(mc.IC_RANGES):
            if lo <= m <= hi:
                out[g].append(i)
                break
        else:
            raise ValueError(f"layer {i} (mid-depth {m:.3f} m) is in no ic range {mc.IC_RANGES}")
    return out


def group_values(case, name, biased):
    """Nominal per group, from the (biased) soil table of model_config."""
    cfg = mc.get_case(case)
    src = mc.biased_overrides(case) if biased else {
        (z, m): v for z, ms in cfg["soil"].items() for m, v in ms.items()}
    col = PRIOR[name]["col"]
    out = []
    for g in groups(case)[2]:
        zone, layers = (1, g) if case == "NC" else (g[0], g[1])
        zone = zone[0] if isinstance(zone, (list, tuple)) else zone
        mat = next(m for m, ls in LAYERS.items() if layers[0] in ls)
        out.append(float(src[(zone, mat)][col]))
    return out


def fmt(v):
    if isinstance(v, str):
        return f'"{v}"'
    if isinstance(v, dict):
        return "{ min = %r, max = %r }" % (v["min"], v["max"])
    return repr(v)


def lst(items):
    return "[ " + ", ".join(fmt(i) for i in items) + " ]"


def entries(case, names, biased):
    """per-name dicts of the TOML keys."""
    control = groups(case)[0]
    ng = len(groups(case)[2])
    out = []
    for n in names:
        if n == "ic":
            # one value per depth range of the truth (library: ic with pert_control_name 'material' + ic_layers),
            # prior mean = ic_true of the case, whatever the soil bias (the soil bias does not touch the ic)
            truth = [float(v[0]) for v in mc.get_case(case)["ic_true"]]
            ni = len(truth)
            out.append(dict(name=n, control="material", nom=list(truth), mean=list(truth), sigma=[IC_SIGMA] * ni,
                            type=["None"] * ni, bounds=dict(min=IC_BOUNDS[0], max=IC_BOUNDS[1]),
                            transf=["None"] * ni))
        elif n in ARCHIE:
            nom, sd, b = ARCHIE[n]
            out.append(dict(name=n, control="None", nom=nom, mean=nom, sigma=sd, type="None",
                            bounds=dict(min=b[0], max=b[1]), transf="None"))
        else:
            p = PRIOR[n]
            vals = group_values(case, n, biased)
            sig = [round(v * p["cv"], 10) for v in vals] if "cv" in p else [p["sd"]] * ng
            if n == "Ks" and KS_PRIOR == "lognormal":
                sig = [KS_SIGMA_LOG] * ng                    # natural-log units (np.random.lognormal(log(mean), sigma))
            if n == "Ks":
                b = dict(min=min(vals) / 100.0, max=max(vals) * 100.0)
                transf = ["log"] * ng
            else:
                b = dict(min=p["bounds"][0], max=p["bounds"][1])
                transf = ["None"] * ng
            out.append(dict(name=n, control=control, nom=vals, mean=list(vals), sigma=sig,
                            type=["None"] * ng, bounds=b, transf=transf))
    return out


# -----------------------------------------------------------------------------------------------------------
# COMMON prior (Ben 2026-12-17): NC and HC get the SAME prior for every group of a material, so that any NC vs HC
# difference of the posterior comes from the data, not from the prior. Pool = the truth values of that material in
# every (case, zone) of model_config (NC A, HC zone 1 A, HC band = zone 2 A, ...). Centre: midpoint in log space
# (geometric mean of min and max; n_VG: arithmetic midpoint), sigma = max(default prior width, half-range / 1.5),
# so every truth lies within ~1.5 sigma. ic: mean of the two ic_true per depth range. thetar_VG is not perturbed
# (stays at the soil table of each case). Used by the twin runs and the real-data runs (da_ert_esmda_real.py).
# -----------------------------------------------------------------------------------------------------------
COMMON_SPAN = 1.5


def _pool(name, mat):
    col = PRIOR[name]["col"]
    return [float(v[col]) for case in ("NC", "HC") for z, ms in mc.get_case(case)["soil"].items()
            for m, v in ms.items() if m == mat]


def common_value(name, mat):
    """(centre, sigma) of the common prior of ``name`` for material ``mat``."""
    v = np.array(_pool(name, mat))
    lo, hi = v.min(), v.max()
    if name == "n_VG":
        c = float(lo + hi) / 2.0
    else:
        c = float(np.sqrt(lo * hi))
    half = max(c - lo, hi - c) / COMMON_SPAN
    p = PRIOR[name]
    if name == "Ks" and KS_PRIOR == "lognormal":
        return float(c), float(max(KS_SIGMA_LOG, np.log(hi / lo) / 2.0 / COMMON_SPAN))
    base = c * p["cv"] if "cv" in p else p["sd"]
    return c, float(max(base, half))


def common_ic():
    return [float(np.mean([mc.get_case(c)["ic_true"][i][0] for c in ("NC", "HC")]))
            for i in range(len(mc.get_case("NC")["ic_true"]))]


def common_entries(case, names):
    """Like ``entries`` with the common NC/HC prior (no bias option: the prior is the same for both cases)."""
    control = groups(case)[0]
    gl = groups(case)[2]
    mats = []
    for g in gl:
        layers = g if case == "NC" else g[1]
        mats.append(next(m for m, ls in LAYERS.items() if layers[0] in ls))
    out = []
    for n in names:
        if n == "ic":
            ic = common_ic()
            out.append(dict(name=n, control="material", nom=list(ic), mean=list(ic), sigma=[IC_SIGMA] * len(ic),
                            type=["None"] * len(ic), bounds=dict(min=IC_BOUNDS[0], max=IC_BOUNDS[1]),
                            transf=["None"] * len(ic)))
        elif n in ARCHIE:
            nom, sd, b = ARCHIE[n]
            out.append(dict(name=n, control="None", nom=nom, mean=nom, sigma=sd, type="None",
                            bounds=dict(min=b[0], max=b[1]), transf="None"))
        else:
            cs = [common_value(n, m) for m in mats]
            vals = [float(round(c, 12)) for c, _ in cs]
            sig = [float(round(sd, 12)) for _, sd in cs]
            if n == "Ks":
                allv = [x for m in "ABC" for x in _pool("Ks", m)]
                b = dict(min=min(allv) / 100.0, max=max(allv) * 100.0)
                transf = ["log"] * len(gl)
            else:
                b = dict(min=PRIOR[n]["bounds"][0], max=PRIOR[n]["bounds"][1])
                transf = ["None"] * len(gl)
            out.append(dict(name=n, control=control, nom=vals, mean=list(vals), sigma=sig,
                            type=["None"] * len(gl), bounds=b, transf=transf))
    return out


def upd_keys(case, names):
    ng = len(groups(case)[2])
    keys = ["St. var."]
    for n in names:
        if n in ARCHIE:
            keys.append(n)
        elif n != "ic":
            keys += [f"{n}{k}" for k in range(ng)]
    return keys


def block(case, tag, names, updated, comment, biased=True, common=False):
    es = common_entries(case, names) if common else entries(case, names, biased)
    L = [f"# {comment}", f"[scenario.{case}_{tag}]", f"per_name = {lst(names)}",
         f"pert_control_name = {lst(e['control'] for e in es)}"]
    for key, tk in (("type", "per_type"), ("nom", "per_nom"), ("mean", "per_mean"), ("sigma", "per_sigma"),
                    ("bounds", "per_bounds")):
        L.append(f"{tk} = [\n    " + ",\n    ".join(fmt(e[key]) if not isinstance(e[key], list)
                                                   else lst(e[key]) for e in es) + "\n]")
    L.append("sampling_type = " + lst(["lognormal" if (n == "Ks" and KS_PRIOR == "lognormal") else "normal" for n in names]))
    L.append("transf_type = [\n    " + ",\n    ".join(
        lst(e["transf"]) if isinstance(e["transf"], list) else fmt(e["transf"]) for e in es) + "\n]")
    ckey = groups(case)[1]
    L.append(f"{ckey} = " + repr(groups(case)[2]).replace("range", ""))
    if "ic" in names:
        L.append("ic_layers = " + repr(ic_groups()))
    L.append(f"listUpdateParm = {lst(upd_keys(case, updated))}")
    return "\n".join(L) + "\n"


# (tag, perturbed names, updated names, comment)
MATRIX = [
    ("ic",          ["ic"],                                 [],            "ic only (states)"),
    ("ic_VGP",      ["ic"] + VGP,                           [],            "ic + VGP perturbed, states updated"),
    ("ic_VGP_upd",  ["ic"] + VGP,                           VGP,           "ic + VGP perturbed AND updated"),
    ("ic_Ks_upd",   ["ic", "Ks"],                           ["Ks"],        "ic + Ks perturbed AND updated"),
    ("ic_Archie_upd", ["ic"] + list(ARCHIE),                list(ARCHIE),  "ic + Archie (a, m, n) updated"),
    ("ic_VGP_Ks_upd", ["ic"] + VGP + ["Ks"],                VGP + ["Ks"],  "ic + VGP + Ks updated"),
    ("full_upd",    ["ic"] + VGP + ["Ks"] + list(ARCHIE),   VGP + ["Ks"] + list(ARCHIE),
     "ic + VGP + Ks + Archie, all updated"),
]
# common NC/HC prior (common_entries): twin runs (psi_s, n, Ks) and real-data runs (+ Archie a, m, n)
COMMON = [
    ("common_SATn_Ks_upd", ["ic", "SATCELL_VG", "n_VG", "Ks"], ["SATCELL_VG", "n_VG", "Ks"],
     "COMMON NC/HC prior: psi_s, n, Ks per material updated (thetar fixed at each case's table)"),
    ("common_SATn_Ks_Archie_upd", ["ic", "SATCELL_VG", "n_VG", "Ks"] + list(ARCHIE),
     ["SATCELL_VG", "n_VG", "Ks"] + list(ARCHIE),
     "COMMON NC/HC prior + Archie a, m, n: real-data ES-MDA (da_ert_esmda_real.py, REAL_CASE=NC|HC)"),
]
EXT = [("ic_Ks_Kzr_upd", ["ic", "Ks", "Kz_ratio"], ["Ks", "Kz_ratio"],
        "EXTENSION (library not ready): Ks + Kz_ratio updated; HC: prior ratio 0.1 vs true 0.017")]

HEADER = """# GENERATED by make_scenarios.py -- edit the script, not this file.
# [scenario.<CASE>_<tag>], CASE in NC / HC; read by nb7 (tomllib.load(...)['scenario'][name]).
# NC: control 'material' (material_layers); HC: 'zone_material' (zone_material_layers).
# Prior nominals: biased model (model_config.biased_overrides) unless generated with --no-bias.

"""


def freeze_scenario(sc, rel=1e-9):
    """Copy of a scenario with every prior sigma ~ 0: all members sit at the prior nominals (set-up sanity check,
    da_ert_synthetic.py --no-perturb). Not exactly 0, in case the library validator refuses sigma = 0:
    normal / uniform sigma = rel x |mean| (rel if the mean is 0); lognormal sigma (log units) = rel.
    Keeps the structure of per_sigma (scalar or one value per group)."""
    import copy
    out = copy.deepcopy(sc)

    def one(mean, samp):
        return rel if samp == 'lognormal' or not mean else rel * abs(float(mean))

    new = []
    for m, s, samp in zip(out['per_mean'], out['per_sigma'], out['sampling_type']):
        new.append([one(mm, samp) for mm in m] if isinstance(s, (list, tuple)) else
                   one(m[0] if isinstance(m, (list, tuple)) else m, samp))
    out['per_sigma'] = new
    return out


def build(biased=True, kz_ratio=False):
    text = HEADER
    for case in ("NC", "HC"):
        for tag, names, upd, com in MATRIX:
            text += block(case, tag, names, upd, com, biased) + "\n"
        for tag, names, upd, com in COMMON:
            text += block(case, tag, names, upd, com, common=True) + "\n"
        if kz_ratio and case == "HC":
            tag, names, upd, com = EXT[0]
            text += f"# {com}\n# (not written: Kz_ratio unknown to the library; see synthetic_twin_plan.md, section 12)\n\n"
    return text


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "scenarios_twin.toml"))
    ap.add_argument("--no-bias", action="store_true")
    ap.add_argument("--kz-ratio", action="store_true")
    a = ap.parse_args()
    with open(a.out, "w") as f:
        f.write(build(not a.no_bias, a.kz_ratio))
    print("written:", a.out)
