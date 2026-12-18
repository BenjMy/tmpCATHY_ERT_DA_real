"""Temperature correction of ERT data to a reference temperature (25 degC), from the 5TE soil sensors.

numpy + pandas only. Used by nb6 after the filter chain (plan 2026-12-17: sigma_w fixed at the measured
588 uS/cm, taken as a 25 degC value, so the data are brought to 25 degC too).

Ratio law (Hayley et al. 2007): sigma_T = sigma_25 (1 + alpha (T - 25)), alpha = 0.02 /degC, hence
R_25 = R_T (1 + alpha (T - T_ref)). The relative errors are unchanged (a factor per row).

Temperature of a quadrupole = sensor temperature at the acquisition time, linearly interpolated in time
(30-min records) and in depth at the mean depth of its four electrodes. The sensors are at 15, 30 and 50 cm:
shallower electrodes take the 15 cm value and deeper ones the 50 cm value (no extrapolation; the diurnal
swing of the top centimetres is not seen).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ALPHA = 0.02
T_REF = 25.0
SENSOR_DEPTHS = (0.15, 0.30, 0.50)        # Port 1, 2, 3 of data/sensors/st5.csv


def read_sensor_temperature(csv_file, depths=SENSOR_DEPTHS):
    """5TE export (3 header rows) -> DataFrame indexed by time, one column per sensor depth [m], degC."""
    df = pd.read_csv(csv_file, skiprows=[1, 2], header=0)
    t = pd.to_datetime(df.iloc[:, 0], format='%d/%m/%Y %H:%M')
    temp = df.iloc[:, [2, 5, 8]].astype(float).values         # VWC, Temp, EC per port
    out = pd.DataFrame(temp, index=pd.DatetimeIndex(t, name='time'), columns=list(depths))
    return out[~out.index.duplicated()].sort_index()


def temperature_at(temps, when, depth_m):
    """Temperature [degC] at time ``when`` (Timestamp) and depth(s) ``depth_m`` [m, positive down]."""
    when = pd.Timestamp(when)
    if when < temps.index[0] or when > temps.index[-1]:
        raise ValueError(f"{when} outside the sensor record {temps.index[0]} - {temps.index[-1]}")
    tsec = (temps.index - temps.index[0]).total_seconds().values
    w = (when - temps.index[0]).total_seconds()
    prof = np.array([np.interp(w, tsec, temps[c].values) for c in temps.columns])
    z = np.asarray(temps.columns, float)
    return np.interp(np.asarray(depth_m, float), z, prof)


def quadrupole_depths(elecs, abmn):
    """Mean depth [m, positive down] of the 4 electrodes of each row; elecs [n, 3] with z <= 0 (pygimli),
    abmn [rows, 4] 0-based electrode indices."""
    z = -np.asarray(elecs, float)[:, 2]
    return z[np.asarray(abmn, int)].mean(axis=1)


def correction_factor(T, alpha=ALPHA, t_ref=T_REF):
    """Factor f with R_ref = f * R_T."""
    return 1.0 + alpha * (np.asarray(T, float) - t_ref)


def correct_tldat(src, dst, temps, when, alpha=ALPHA, t_ref=T_REF):
    """Copy a pygimli data file (.tldat/.dat) with its 'r' (and 'rhoa' if present) column brought to t_ref.
    Returns the per-row temperatures [degC]."""
    from ert_data import read_electrodes
    with open(src) as f:
        lines = f.read().split('\n')
    nel = int(lines[0].split()[0])
    i0 = 2 + nel
    ndat = int(lines[i0].split()[0])
    cols = lines[i0 + 1].lstrip('#').split()
    rows = [l.split() for l in lines[i0 + 2:i0 + 2 + ndat]]
    idx = np.array([[float(r[cols.index(c)]) for c in 'abmn'] for r in rows]).astype(int)
    # pygimli files are 1-based (0 = no electrode, e.g. pole): use the existing ones only
    elecs = read_electrodes(src)
    zpos = -elecs[:, 2]
    depth = np.array([zpos[i[i > 0] - 1].mean() for i in idx])
    T = temperature_at(temps, when, depth)
    fac = correction_factor(T, alpha, t_ref)
    for c in ('r', 'rhoa'):
        if c in cols:
            j = cols.index(c)
            for r, k in zip(rows, fac):
                r[j] = f"{float(r[j]) * k:.8g}"
    out = lines[:i0 + 2] + ['\t'.join(r) for r in rows] + lines[i0 + 2 + ndat:]
    with open(dst, 'w') as f:
        f.write('\n'.join(out))
    return T
