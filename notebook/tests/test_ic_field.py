"""Spatial ic prior: the field is zero-mean, correlated over corr_len, deterministic, and it breaks the per-layer perfect correlation."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import ic_field as F  # noqa: E402

G = np.stack(np.meshgrid(np.linspace(0, 5, 11), np.linspace(0, 5, 11), [-1.0]), -1).reshape(-1, 3)


def test_deterministic_and_member_specific():
    a, b = F.member_field(G, 1.0, 0.5, 3, 0), F.member_field(G, 1.0, 0.5, 3, 0)
    assert np.array_equal(a, b)
    assert not np.allclose(a, F.member_field(G, 1.0, 0.5, 3, 1))


def test_variance_and_correlation_decay():
    X = np.array([F.member_field(G, 1.0, 0.5, 1, m) for m in range(400)])
    assert abs(X.std() - 0.5) < 0.05
    C = np.corrcoef(X.T); D = np.linalg.norm(G[:, None] - G[None], axis=2)
    assert C[(D > 0.4) & (D < 0.6)].mean() > 0.5          # ~exp(-0.5)=0.61
    assert abs(C[D > 4.0].mean()) < 0.15                  # far nodes ~ independent: no domain-wide mode


def test_add_field_respects_bounds_and_wrapper_only_in_member_call():
    out = F.add_field(np.full(len(G), -0.1), np.full(len(G), 5.0)); assert out.max() <= -0.05
    class D:
        calls = []
        def update_ic(self, **k): D.calls.append(k['pressure_head_ini'].copy())
        def _update_ic_member(self, cycle_nb, dpp, ens_nb, key, sh): self.update_ic(INDP=1, pressure_head_ini=np.full(len(G), -1.5))
    F.install(D, G, 1.0, 0.5, 1)
    d = D(); d.update_ic(INDP=1, pressure_head_ini=np.full(len(G), -1.5))          # analysis path: untouched
    assert np.allclose(D.calls[-1], -1.5)
    d._update_ic_member(0, None, 2, 'ic0', False)                                  # initial path: field added
    assert D.calls[-1].std() > 0.1 and abs(D.calls[-1].mean() + 1.5) < 0.5
    d._update_ic_member(3, None, 2, 'ic0', False)                                  # later cycle: wrapper off
    assert np.allclose(D.calls[-1], -1.5)
