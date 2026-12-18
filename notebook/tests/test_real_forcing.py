# Tests of real_forcing.py (FAO-56 hourly ET0, volume-preserving atmbc values, spin-up forcing). numpy/pandas.
#   cd notebook && python -m pytest tests/test_real_forcing.py
import os

import numpy as np
import pandas as pd
import pytest

import real_forcing as F

NB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATION = os.path.join(NB, '..', 'data', 'weatherstation_oct23.csv')
IRR = pd.Timestamp('2023-10-09 11:00')
needs_station = pytest.mark.skipif(not os.path.isfile(STATION), reason='station csv not in the repo')


def test_atmbc_values_keep_the_volume():
    rng = np.random.default_rng(0)
    tb = np.arange(0, 48 * 3600, 3600.0)
    q = rng.normal(0, 1e-7, tb.size)
    times = np.unique(np.concatenate([np.arange(0, 48 * 3600 + 1, 3600.0), rng.uniform(0, 48 * 3600, 30)]))
    v = F.atmbc_values(times, (tb, tb + 3600, q))
    assert np.trapezoid(v, times) == pytest.approx(np.sum(q * 3600), rel=1e-2, abs=1e-6)


def test_irrigation_is_exact_on_its_edges():
    t0 = IRR - pd.Timedelta(hours=3)
    p = F.irrigation_pieces(t0, IRR, 30, 0.0375)
    times = F.forcing_times(6 * 3600, p[0][0], p[1][0])
    assert {3 * 3600.0, 3 * 3600.0 + 1800} <= set(times)
    assert np.trapezoid(F.atmbc_values(times, p), times) == pytest.approx(0.0375, rel=1e-9)


def test_extraterrestrial_radiation_peaks_after_noon_cet():
    """Legnaro is 3 deg west of the CET meridian: solar noon ~ 12:13 CET (+/- equation of time)."""
    t = pd.date_range('2023-10-09 00:30', periods=24, freq='h')
    ra = F._ra_hourly(t)
    assert t[np.argmax(ra)].hour in (11, 12)
    assert ra[:5].max() == 0 and ra[-4:].max() == 0
    assert 1.5 < ra.max() < 3.5                                   # MJ m-2 h-1 in October at 45 N


@needs_station
def test_et0_is_plausible_for_october():
    st = F.read_station(STATION)
    daily = F.et0_fao56_hourly(st).resample('D').sum()['2023-10-02':'2023-10-22']
    assert 0.2 < daily.min() and daily.max() < 4.5 and 1.5 < daily.mean() < 3.0


@needs_station
def test_real_forcing_with_spin_up():
    t0 = IRR - pd.Timedelta(hours=3 + 7 * 24)
    t_end = (7 * 24 + 3 + 72) * 3600.0
    ert = [t0_h * 3600.0 for t0_h in (175.2, 200.0)]
    f = F.build_real_forcing(STATION, t0, t_end, IRR, 30, 0.0375, extra_times=ert)
    i = f['info']
    assert set(ert) <= set(f['times']) and f['times'][0] == 0 and f['times'][-1] == t_end
    assert i['irr_model_mm'] == pytest.approx(37.5)
    assert i['uniform_mm'] == pytest.approx(i['rain_mm'] - i['et0_mm'], abs=0.2)
    assert np.all(f['irr'][f['times'] < (7 * 24 + 2) * 3600] == 0)
    with pytest.raises(ValueError):
        F.build_real_forcing(STATION, pd.Timestamp('2023-09-20'), t_end, IRR, 30, 0.0375)
