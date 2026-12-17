"""Real atmospheric forcing of the Agripolis plots (rain, FAO-56 reference ET, irrigation) for CATHY atmbc.

numpy + pandas only. Used by nb6 for the real-data run with a spin-up before the irrigation (plan 2026-12-17).

Data: data/weatherstation_oct23.csv (hourly station export, 1 Oct - 1 Nov 2023, recovered from
data/.ipynb_checkpoints/): TEMP_AVG [degC], PRECIP [mm in the hour ending at HOUR], HUMID_MIN/MAX [%],
RADSOL [MJ m-2 h-1, assumed], WINDVEL_MID [m/s at WIND_HEIGHT_M, assumed]. The row HOUR = h of day d covers
(h-1, h]; HOUR 00 is midnight of the next day.

Flux convention of CATHY atmbc (netValue): m/s, positive = water INTO the soil (rain, irrigation), negative =
potential evaporation (CATHY limits it with the soil state: PCANA / PCREF / PCWLT of the soil file).

With IETO = 1 CATHY interpolates linearly between atmbc times; ``atmbc_values`` gives, at every atmbc time, the
mean flux over the half-way interval around it, so that the trapezoid integral keeps the water volume.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Agripolis (Legnaro, Padova)
LAT_DEG = 45.35
LON_DEG = 11.95
ELEV_M = 8.0
WIND_HEIGHT_M = 10.0          # ASSUMED station anemometer height (FAO-56 eq. 47 converts it to 2 m)
TZ_MERIDIAN_DEG = 15.0        # station hours read as CET (UTC+1, no daylight saving)


def read_station(csv_file):
    """Hourly station table indexed by the END of each hour (pandas Timestamp), columns T, P_mm, RH, Rs, u."""
    w = pd.read_csv(csv_file)
    t = pd.to_datetime(dict(year=w.YEAR, month=w.MONTH, day=w.DAY)) + pd.to_timedelta(w.HOUR, 'h')
    out = pd.DataFrame({'T': w.TEMP_AVG.astype(float), 'P_mm': w.PRECIP.astype(float),
                        'RH': (w.HUMID_MIN.astype(float) + w.HUMID_MAX.astype(float)) / 2,
                        'Rs': w.RADSOL.astype(float), 'u': w.WINDVEL_MID.astype(float)})
    out.index = pd.DatetimeIndex(t, name='t_end')
    out = out[~out.index.duplicated()].sort_index()
    return out


def _ra_hourly(t_mid, lat_deg=LAT_DEG, lon_deg=LON_DEG, lz_deg=TZ_MERIDIAN_DEG):
    """Extraterrestrial radiation of the hour centred on t_mid [MJ m-2 h-1] (FAO-56 eq. 28-33)."""
    J = t_mid.dayofyear.values
    hour = t_mid.hour.values + t_mid.minute.values / 60.0
    phi = np.deg2rad(lat_deg)
    dr = 1 + 0.033 * np.cos(2 * np.pi * J / 365)
    dec = 0.409 * np.sin(2 * np.pi * J / 365 - 1.39)
    b = 2 * np.pi * (J - 81) / 364
    sc = 0.1645 * np.sin(2 * b) - 0.1255 * np.cos(b) - 0.025 * np.sin(b)
    omega = np.pi / 12 * ((hour + 0.06667 * (lz_deg - lon_deg) * -1 + sc) - 12)   # east of Lz: lon > Lz
    w1, w2 = omega - np.pi / 24, omega + np.pi / 24
    ws = np.arccos(np.clip(-np.tan(phi) * np.tan(dec), -1, 1))
    w1, w2 = np.clip(w1, -ws, ws), np.clip(w2, -ws, ws)
    ra = 12 * 60 / np.pi * 0.0820 * dr * ((w2 - w1) * np.sin(phi) * np.sin(dec)
                                          + np.cos(phi) * np.cos(dec) * (np.sin(w2) - np.sin(w1)))
    return np.maximum(ra, 0.0)


def et0_fao56_hourly(st, elev_m=ELEV_M, wind_height_m=WIND_HEIGHT_M):
    """FAO-56 Penman-Monteith hourly reference ET [mm/h] (Allen et al. 1998, eq. 53) of ``read_station`` rows."""
    T, RH, Rs = st['T'].values, st['RH'].values, st['Rs'].values
    u2 = st['u'].values * 4.87 / np.log(67.8 * wind_height_m - 5.42)
    es = 0.6108 * np.exp(17.27 * T / (T + 237.3))
    ea = es * np.clip(RH, 0, 100) / 100
    delta = 4098 * es / (T + 237.3) ** 2
    gamma = 0.000665 * 101.3 * ((293 - 0.0065 * elev_m) / 293) ** 5.26
    ra = _ra_hourly(st.index - pd.Timedelta(minutes=30))
    rso = (0.75 + 2e-5 * elev_m) * ra
    ratio = pd.Series(np.where(rso > 0.05, np.clip(Rs / np.maximum(rso, 1e-9), 0.25, 1.0), np.nan),
                      index=st.index).ffill().fillna(0.7).values        # night: ratio of the last daylight hour
    rnl = 2.043e-10 * (T + 273.16) ** 4 * (0.34 - 0.14 * np.sqrt(ea)) * (1.35 * ratio - 0.35)
    rn = 0.77 * Rs - rnl
    day = rn > 0
    G = np.where(day, 0.1, 0.5) * rn
    cd = np.where(day, 0.24, 0.96)
    et0 = (0.408 * delta * (rn - G) + gamma * 37 / (T + 273) * u2 * (es - ea)) / (delta + gamma * (1 + cd * u2))
    return pd.Series(np.maximum(et0, 0.0), index=st.index, name='ET0_mm')


def flux_cumulative(st, et0, t0, kc=1.0, rain_factor=1.0):
    """Cumulative uniform net flux V(t) [m] from t0 (Timestamp) as a function of seconds since t0:
    rain - kc * ET0, both piecewise constant over each station hour (hour (h-1, h])."""
    q_mm_h = rain_factor * st['P_mm'].values - kc * et0.reindex(st.index).fillna(0.0).values
    t_end = (st.index - t0).total_seconds().values
    t_beg = t_end - 3600.0
    return t_beg, t_end, q_mm_h / 1000.0 / 3600.0                       # m/s per hour


def _cum(tb, te, q, t):
    """Integral of the piecewise constant q (on [tb, te)) from -inf to t [m]."""
    t = np.atleast_1d(np.asarray(t, float))
    return (np.clip(t[:, None] - tb[None, :], 0, (te - tb)[None, :]) * q[None, :]).sum(axis=1)


def atmbc_values(times_s, pieces):
    """Value at every atmbc time [m/s] = mean flux over [mid(t_{i-1}, t_i), mid(t_i, t_{i+1})]
    (ends: half intervals), so that CATHY's linear interpolation (IETO = 1) keeps the volume.
    ``pieces`` = (t_begin, t_end, flux) arrays of piecewise-constant fluxes in s since the model start."""
    t = np.asarray(times_s, float)
    mids = np.concatenate([[t[0]], (t[1:] + t[:-1]) / 2, [t[-1]]])
    tb, te, q = (np.asarray(a, float) for a in pieces)
    vol = _cum(tb, te, q, mids)
    width = np.diff(mids)
    with np.errstate(invalid='ignore', divide='ignore'):
        v = np.diff(vol) / width
    # a zero-width end interval (t[0] or t[-1]): value of the flux at that time
    for i in np.flatnonzero(width <= 0):
        on = (tb <= t[i]) & (t[i] < te)
        v[i] = q[on][0] if on.any() else 0.0
    return v


def irrigation_pieces(t0, start, duration_min, depth_m):
    """(t_begin, t_end, flux) of one irrigation event, in s since t0 (flux in m/s over the irrigated area)."""
    tb = (pd.Timestamp(start) - t0).total_seconds()
    te = tb + duration_min * 60.0
    return np.array([tb]), np.array([te]), np.array([depth_m / (te - tb)])


def forcing_times(t_end_s, irr_tb, irr_te, extra_times=None, step_s=3600.0, fine_s=600.0, fine_pad_s=3600.0):
    """atmbc/output time vector [s]: hourly from 0 to t_end_s, 10-min steps from ``fine_pad_s`` before the
    irrigation to ``fine_pad_s`` after it (the irrigation edges included), plus ``extra_times`` (ERT surveys)."""
    t = [np.arange(0.0, t_end_s + step_s, step_s),
         np.arange(max(0.0, irr_tb - fine_pad_s), irr_te + fine_pad_s + fine_s, fine_s), [irr_tb, irr_te]]
    if extra_times is not None and len(extra_times):
        t.append(np.asarray(extra_times, float))
    t = np.unique(np.round(np.concatenate([np.atleast_1d(np.asarray(x, float)) for x in t]), 3))
    return t[(t >= 0) & (t <= max(t_end_s, t.max()))]


def build_real_forcing(station_csv, t0, t_end_s, irr_start, irr_duration_min, irr_depth_m,
                       extra_times=None, kc=1.0, rain_factor=1.0, wind_height_m=WIND_HEIGHT_M):
    """Everything ``nc_model.setup_model(forcing=...)`` needs: dict(times, uniform, irr, info).

    t0: model start (Timestamp, e.g. irrigation - spin-up - 3 h); t_end_s: model end [s since t0];
    uniform: rain - kc ET0 at every atmbc time [m/s] (whole surface); irr: irrigation flux [m/s] (added on the
    irrigated area only). info: totals [mm] for the log and the tests."""
    t0 = pd.Timestamp(t0)
    st = read_station(station_csv)
    first, last = st.index.min() - pd.Timedelta(hours=1), st.index.max()
    t_end_abs = t0 + pd.Timedelta(seconds=float(t_end_s))
    if t0 < first or t_end_abs > last:
        raise ValueError(f"forcing {t0} - {t_end_abs} outside the station record {first} - {last}")
    et0 = et0_fao56_hourly(st, wind_height_m=wind_height_m)
    uni = flux_cumulative(st, et0, t0, kc, rain_factor)
    irr = irrigation_pieces(t0, irr_start, irr_duration_min, irr_depth_m)
    times = forcing_times(float(t_end_s), irr[0][0], irr[1][0], extra_times)
    v_uni, v_irr = atmbc_values(times, uni), atmbc_values(times, irr)
    sel = (st.index > t0) & (st.index <= t_end_abs)
    info = dict(rain_mm=float(st.loc[sel, 'P_mm'].sum() * rain_factor), et0_mm=float(et0[sel].sum()),
                irr_mm=irr_depth_m * 1000.0, kc=kc, n_times=len(times),
                uniform_mm=float(np.trapezoid(v_uni, times) * 1000.0),
                irr_model_mm=float(np.trapezoid(v_irr, times) * 1000.0))
    return dict(times=times, uniform=v_uni, irr=v_irr, info=info)
