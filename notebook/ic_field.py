"""Spatially correlated initial pressure head (optional prior for 'ic').

The per-layer ic prior makes the ensemble vary through a few domain-wide offsets: every node of a layer is
perfectly correlated, so the ERT block (6.5 % of the nodes) moves the whole domain. This adds, at cycle 0,
a zero-mean Gaussian random field with an exponential covariance (sigma, corr_len) to each member's nodal
initial head. Off by default; pyCATHY is not modified (DA._update_ic_member / DA.update_ic are wrapped)."""
import os

import numpy as np

PSI_BOUNDS = (-5.0, -0.05)        # same as make_scenarios.IC_BOUNDS


def gaussian_field(nodes, corr_len, sigma, seed):
    """One zero-mean field on `nodes` (n,3): covariance sigma^2 exp(-d/corr_len). Deterministic in `seed`."""
    nodes = np.asarray(nodes, float)
    assert corr_len > 0 and sigma >= 0
    d = np.linalg.norm(nodes[:, None, :] - nodes[None, :, :], axis=2)
    C = sigma ** 2 * np.exp(-d / corr_len) + 1e-8 * sigma ** 2 * np.eye(len(nodes))
    return np.linalg.cholesky(C) @ np.random.default_rng(seed).standard_normal(len(nodes))


def member_field(nodes, corr_len, sigma, seed, member):
    return gaussian_field(nodes, corr_len, sigma, [int(seed), 7919, int(member)])


def add_field(psi_nodes, field, bounds=PSI_BOUNDS):
    out = np.asarray(psi_nodes, float) + field
    return np.clip(out, *bounds)


def install(DA_cls, nodes, corr_len, sigma, seed):
    """Wrap DA_cls._update_ic_member so that the initial nodal head (cycle 0, INDP=1) gets the member's field.
    The analysis calls update_ic too, but outside _update_ic_member, so it is never touched."""
    orig_member, orig_update = DA_cls._update_ic_member, DA_cls.update_ic
    cache = {}

    def update_ic(self, *a, **k):
        m = getattr(self, '_ic_field_member', None)
        if m is not None and k.get('INDP') == 1:
            if m not in cache:
                cache[m] = member_field(nodes, corr_len, sigma, seed, m)
            k = dict(k, pressure_head_ini=add_field(k['pressure_head_ini'], cache[m]))
        return orig_update(self, *a, **k)

    def _update_ic_member(self, cycle_nb, dict_parm_pert, ens_nb, key, shellprint_update):
        self._ic_field_member = int(ens_nb) if cycle_nb == 0 else None
        try:
            return orig_member(self, cycle_nb, dict_parm_pert, ens_nb, key, shellprint_update)
        finally:
            self._ic_field_member = None

    DA_cls.update_ic, DA_cls._update_ic_member = update_ic, _update_ic_member
    return cache
