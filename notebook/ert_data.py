"""Generic ERT data helpers for DA (moved out of the Agripolis ``nc_model.py``).

``filter_tldat`` and ``read_electrodes`` need only numpy; ``unreliable_quadrupoles`` imports
pygimli lazily (homogeneous-medium test of the forward on the mesh the DA really uses).
"""
import logging
import os

import numpy as np

logger = logging.getLogger(__name__)


def read_electrodes(data_file):
    """Electrode positions [n, 3] from a pygimli .shm/.tldat/.dat header
    (line 0 = n, line 1 = '# x y z', then n lines). No pygimli needed."""
    with open(data_file) as f:
        n = int(f.readline().split()[0])
        f.readline()
        return np.array([[float(v) for v in f.readline().split()[:3]] for _ in range(n)])


def filter_tldat(src, dst, err_max=900.0, min_abs_r=0.0, drop=None, keep_keys=None):
    """Copy a pygimli data file keeping only usable quadrupoles; returns (n_kept, n_total).

    Drops rows with err >= err_max (the 999.99 placeholder of the processing) and, if
    min_abs_r > 0, rows with |r| < min_abs_r. ``keep_keys``: optional set of orientation-free
    quadrupole keys (``ert_error_model.quad_key``); rows whose (a, b, m, n) is not in it are
    dropped (filter chain of the raw normal/reciprocal data). ``drop``: optional bool mask
    (True = drop) over the rows that survive these filters. Electrodes are kept, the count
    line is rewritten. Default arguments = the behaviour before ``keep_keys`` existed.
    """
    with open(src) as f:
        lines = f.read().split('\n')
    nel = int(lines[0].split()[0])
    i0 = 2 + nel
    ndat = int(lines[i0].split()[0])
    header = lines[i0 + 1]
    cols = header.lstrip('#').split()
    if not {'err', 'r'} <= set(cols):
        raise ValueError(f"unexpected columns in {src}: {cols}")
    ie, ir = cols.index('err'), cols.index('r')
    rows = [l for l in lines[i0 + 2:i0 + 2 + ndat] if l.strip()]
    if len(rows) != ndat:
        raise ValueError(f"{src}: {len(rows)} rows read, {ndat} announced")
    keep = [l for l in rows
            if float(l.split()[ie]) < err_max and abs(float(l.split()[ir])) >= min_abs_r]
    if keep_keys is not None:
        from ert_error_model import quad_key
        ia, ib, im, i_n = (cols.index(c) for c in ('a', 'b', 'm', 'n'))
        keep = [l for l in keep
                if quad_key(*(float(l.split()[i]) for i in (ia, ib, im, i_n))) in keep_keys]
    if drop is not None:
        drop = np.asarray(drop, dtype=bool)
        if drop.size != len(keep):
            raise ValueError(f"drop mask ({drop.size}) != kept rows ({len(keep)})")
        keep = [l for l, d in zip(keep, drop) if not d]
    if not keep:
        raise ValueError(f"{src}: every quadrupole filtered out")
    out = lines[:i0] + [str(len(keep)), header] + keep + lines[i0 + 2 + ndat:]
    with open(dst, 'w') as f:
        f.write('\n'.join(out))
    return len(keep), ndat


def set_ert_boundary_markers(mesh):
    """-1 = free surface (top), -2 = mixed/far field on the other outer faces, for a mesh read
    from .vtk (all markers 0 = closed Neumann box, biased potentials). A mesh that already
    carries -2 is left unchanged. Same rule as ``simulate_ERT.create_ERT_survey_pg``."""
    if (np.asarray(mesh.boundaryMarkers()) == -2).any():
        return mesh
    mesh.createNeighborInfos()
    ztop = mesh.zmax()
    for b in mesh.boundaries():
        if b.outside():
            b.setMarker(-1 if abs(b.center().z() - ztop) < 1e-9 else -2)
    return mesh


def unreliable_quadrupoles(mesh_file, scheme_file, tol=0.1, rho=30.0, verbose=True):
    """Bool mask (True = unreliable) over the rows of ``scheme_file``: homogeneous-medium test
    of the forward on EXACTLY ``mesh_file``; rhoa/rho must be 1 within ``tol`` (NaN = unreliable).
    Median far from 1 = global bias (markers, boundaries); median ~1 with wide tails = coarse
    mesh / weak signals."""
    import pygimli as pg
    from pygimli.physics import ert

    mesh = set_ert_boundary_markers(pg.load(mesh_file, verbose=False))
    scheme = pg.load(scheme_file)
    if verbose:
        logger.info("fwd test: %s, %d cells, markers %s", os.path.basename(mesh_file),
                    mesh.cellCount(), np.unique(mesh.boundaryMarkers()).tolist())
    het = ert.simulate(mesh, res=np.full(mesh.cellCount(), float(rho)), scheme=scheme,
                       noiseLevel=0, noiseAbs=0, verbose=False)
    ratio = np.asarray(het['rhoa'], dtype=float) / rho
    bad = ~(np.abs(ratio - 1.0) <= tol)
    if verbose:
        logger.info("fwd test rhoa/rho: median %.3f, 5-95%% [%.3f, %.3f], %d/%d outside +-%.0f%%",
                    np.nanmedian(ratio), np.nanpercentile(ratio, 5), np.nanpercentile(ratio, 95),
                    int(bad.sum()), bad.size, tol * 100)
    return bad


# ---------------------------------------------------------------------------------------------------------
# layered-reference forward check (replaces the homogeneous test, which singularity removal makes vacuous)
# ---------------------------------------------------------------------------------------------------------
LAYERED_REF_MODEL = ((0.20, 30.0), (0.44, 20.0), (None, 45.0))   # (bottom depth [m] | None, rho [Ohm m])


def _layered_res(mesh, layers=LAYERED_REF_MODEL):
    z = np.array([c.center().z() for c in mesh.cells()])
    zt = z.max() if mesh.dim() == 3 else 0.0
    zt = max(zt, 0.0)
    res = np.full(z.size, float(layers[-1][1]))
    for bottom, rho in reversed(layers[:-1]):
        res[z > zt - bottom] = rho
    return res


def reference_grid(elecs, h=0.05, pad=0.3, extent=40.0, growth=1.35):
    """Open hexahedral grid (pygimli) around ``elecs`` [n, 3] (z <= 0, surface z = 0): ``h`` cells over the
    array (+``pad``), every electrode coordinate on a node, geometric growth out to ``extent`` m laterally
    and in depth; -1 marker on the surface, -2 (mixed) on the other outer faces."""
    import pygimli as pg
    E = np.asarray(elecs, float)

    def axis(lo, hi, coords, out_lo, out_hi):
        core = np.unique(np.round(np.r_[np.arange(lo, hi + h / 2, h), coords], 4))
        left, right, d, x0, x1 = [], [], h, core[0], core[-1]
        while (out_lo and x0 > lo - extent) or (out_hi and x1 < hi + extent):
            d *= growth
            if out_lo and x0 > lo - extent:
                x0 -= d; left.append(x0)
            if out_hi and x1 < hi + extent:
                x1 += d; right.append(x1)
        return np.unique(np.round(np.r_[left[::-1], core, right], 4))

    xs = axis(E[:, 0].min() - pad, E[:, 0].max() + pad, E[:, 0], True, True)
    ys = axis(E[:, 1].min() - pad, E[:, 1].max() + pad, E[:, 1], True, True)
    zs = axis(E[:, 2].min() - pad, 0.0, E[:, 2], True, False)
    zs = zs[zs <= 0]
    mesh = pg.createGrid(x=xs, y=ys, z=zs)
    for b in mesh.boundaries():
        if b.outside():
            b.setMarker(-1 if b.center().z() > -1e-6 else -2)
    return mesh


def layered_reference_check(mesh_file, scheme_file, tol=0.10, ref_tol=0.05, layers=LAYERED_REF_MODEL,
                            cache_dir=None, verbose=True):
    """Bool mask (True = unreliable) over the rows of ``scheme_file``, from a LAYERED model.

    The DA forward (``mesh_file`` with pygimli's default singularity removal, as pyCATHY's simulate_ERT)
    is compared with an enlarged open reference grid (``reference_grid``, no singularity removal);
    rows off by more than ``tol`` are unreliable. Rows where the reference itself misses the analytic
    homogeneous half-space by more than ``ref_tol`` are flagged too (cannot be checked). The homogeneous
    test (``unreliable_quadrupoles``) cannot fail with singularity removal: this one can.
    NC survey 1 (2026-12-17): median +1 %, 5-95 % [0.97, 1.04]; 148 of 4,790 rows flagged (108 off by
    > 10 %, 59 where the reference grid is > 5 % off the half-space; ~6 min once).

    Takes minutes (reference grid ~2e5 cells, 2 forwards): with ``cache_dir`` the result is stored per
    (mesh file, quadrupoles, layers, tol) and reused for every survey with the same sequence."""
    import hashlib
    import pygimli as pg
    from pygimli.physics import ert
    from ert_error_model import halfspace_k

    scheme = pg.load(scheme_file)
    abmn = np.c_[[np.asarray(scheme[c], int) for c in 'abmn']].T
    elecs = np.array([[p.x(), p.y(), p.z()] for p in scheme.sensors()])
    key = None
    if cache_dir:
        hsh = hashlib.sha1()
        with open(mesh_file, 'rb') as f:
            hsh.update(f.read())
        hsh.update(abmn.tobytes()); hsh.update(np.round(elecs, 6).tobytes())
        hsh.update(repr((layers, tol, ref_tol)).encode())
        key = os.path.join(cache_dir, f"layered_ref_{hsh.hexdigest()[:16]}.npz")
        if os.path.isfile(key):
            return np.load(key)['bad']
    k = halfspace_k(elecs, *(abmn.T + 1))
    scheme['k'] = k

    def fwd(mesh, res, sr):
        fop = ert.ERTModelling(sr=sr, verbose=False)
        fop.setData(scheme)
        fop.setMesh(mesh, ignoreRegionManager=True)
        return np.abs(np.asarray(fop.response(pg.Vector(res)), float))     # |rhoa| with k = analytic k

    mesh = set_ert_boundary_markers(pg.load(mesh_file, verbose=False))
    ref = reference_grid(elecs)
    da = fwd(mesh, _layered_res(mesh, layers), True)
    r_ref = fwd(ref, _layered_res(ref, layers), False)
    hom = fwd(ref, np.full(ref.cellCount(), 100.0), False) / 100.0
    ratio = da / r_ref
    bad = ~(np.abs(ratio - 1) <= tol) | ~(np.abs(hom - 1) <= ref_tol)
    if verbose:
        print(f"[layered fwd check] DA mesh {mesh.cellCount()} cells vs reference {ref.cellCount()} cells: "
              f"median {np.nanmedian(ratio):.3f}, 5-95% [{np.nanpercentile(ratio, 5):.3f}, "
              f"{np.nanpercentile(ratio, 95):.3f}], {int(bad.sum())}/{bad.size} flagged "
              f"(> {tol:.0%} off, or reference > {ref_tol:.0%} off the half-space)")
    if key:
        os.makedirs(cache_dir, exist_ok=True)
        np.savez(key, bad=bad, ratio=ratio, hom_ref=hom)
    return bad


def _abmn_of(scheme_file):
    """0-based (a, b, m, n) rows of a pygimli data file, numpy only."""
    with open(scheme_file) as f:
        lines = f.read().split('\n')
    nel = int(lines[0].split()[0])
    i0 = 2 + nel
    ndat = int(lines[i0].split()[0])
    cols = lines[i0 + 1].lstrip('#').split()
    idx = [cols.index(c) for c in 'abmn']
    rows = [l.split() for l in lines[i0 + 2:i0 + 2 + ndat] if l.strip()]
    return np.array([[int(float(r[i])) for i in idx] for r in rows]) - 1


def layered_reference_flags(mesh_file, scheme_files, **kw):
    """{quad_key: unreliable} for every quadrupole of ``scheme_files``: ``layered_reference_check`` runs on
    the first file (the full, unfiltered sequence), then only on files bringing quadrupoles not seen yet."""
    from ert_error_model import quad_key
    table = {}
    for f in scheme_files:
        keys = [quad_key(*(q + 1)) for q in _abmn_of(f)]
        if all(k in table for k in keys):
            continue
        bad = layered_reference_check(mesh_file, f, **kw)
        table.update(zip(keys, (bool(b) for b in bad)))
    return table


def flags_for(scheme_file, table, missing=True):
    """Bool mask over the rows of ``scheme_file`` from a ``layered_reference_flags`` table; quadrupoles not
    in the table get ``missing`` (default True = unreliable)."""
    from ert_error_model import quad_key
    return np.array([table.get(quad_key(*(q + 1)), missing) for q in _abmn_of(scheme_file)], bool)
