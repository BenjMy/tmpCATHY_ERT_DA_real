# Common NC/HC prior of make_scenarios.py (Ben 2026-12-17): same prior for every group of a material in both cases,
# every twin truth within ~1.5 sigma, real-data block with Archie a, m, n.
#   cd notebook && python -m pytest tests/test_common_prior.py
import tomllib

import numpy as np
import pytest

MS = pytest.importorskip("make_scenarios")
import model_config as mc


def _sc(case, tag="common_SATn_Ks_Archie_upd"):
    return tomllib.loads(MS.build())["scenario"][f"{case}_{tag}"]


def _material_of(case, sc):
    groups = sc["material_layers"] if case == "NC" else [g[1] for g in sc["zone_material_layers"]]
    return [next(m for m, ls in mc.MATERIAL_LAYERS_0.items() if g[0] in ls) for g in groups]


def test_same_prior_per_material_in_both_cases():
    nc, hc = _sc("NC"), _sc("HC")
    assert nc["per_name"] == hc["per_name"]
    for i, n in enumerate(nc["per_name"]):
        if n in ("SATCELL_VG", "n_VG", "Ks"):
            pn = dict(zip(_material_of("NC", nc), zip(nc["per_mean"][i], nc["per_sigma"][i])))
            for mat, ms in zip(_material_of("HC", hc), zip(hc["per_mean"][i], hc["per_sigma"][i])):
                assert ms == pytest.approx(pn[mat])
        else:
            assert nc["per_mean"][i] == hc["per_mean"][i] and nc["per_sigma"][i] == hc["per_sigma"][i]


@pytest.mark.parametrize("name", ["SATCELL_VG", "n_VG", "Ks"])
def test_every_truth_within_span(name):
    for mat in "ABC":
        c, sd = MS.common_value(name, mat)
        for v in MS._pool(name, mat):
            if name == "Ks" and MS.KS_PRIOR == "lognormal":
                assert abs(np.log(v / c)) <= MS.COMMON_SPAN * sd + 1e-12
            else:
                assert abs(v - c) <= MS.COMMON_SPAN * sd + 1e-12


def test_ic_is_the_mean_of_the_two_truths_and_update_keys():
    nc, hc = _sc("NC"), _sc("HC")
    i = nc["per_name"].index("ic")
    want = [np.mean([mc.get_case(c)["ic_true"][k][0] for c in ("NC", "HC")]) for k in range(3)]
    assert nc["per_mean"][i] == pytest.approx(want) == hc["per_mean"][i]
    assert len(nc["listUpdateParm"]) == 1 + 3 * 3 + 3 and len(hc["listUpdateParm"]) == 1 + 3 * 4 + 3
    assert "thetar_VG" not in nc["per_name"]
    tw = _sc("HC", "common_SATn_Ks_upd")
    assert not any("Archie" in k for k in tw["listUpdateParm"])
