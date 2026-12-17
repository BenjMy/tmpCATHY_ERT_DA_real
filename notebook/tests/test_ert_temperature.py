# Tests of ert_temperature.py (soil temperature correction of ERT data to 25 degC). numpy/pandas only.
#   cd notebook && python -m pytest tests/test_ert_temperature.py
import os

import numpy as np
import pandas as pd
import pytest

import ert_temperature as T

NB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SENS = os.path.join(NB, '..', 'data', 'sensors', 'st5.csv')
TLDAT = os.path.join(NB, '..', 'data', '3d', 'st5NC', 'procdata', 'st5t20.tldat')


def _temps():
    idx = pd.date_range('2023-10-10', periods=3, freq='30min')
    return pd.DataFrame([[20, 18, 16], [22, 18, 16], [24, 18, 16]], index=idx, columns=[0.15, 0.30, 0.50])


def test_interpolation_and_clipping_in_depth():
    t = _temps()
    when = pd.Timestamp('2023-10-10 00:30')
    assert T.temperature_at(t, when, [0.0, 0.15, 0.225, 0.5, 1.5]) == pytest.approx([22, 22, 20, 16, 16])
    assert T.temperature_at(t, pd.Timestamp('2023-10-10 00:15'), 0.15) == pytest.approx(21)
    with pytest.raises(ValueError):
        T.temperature_at(t, pd.Timestamp('2023-10-11'), 0.2)


def test_factor_is_one_at_reference():
    assert T.correction_factor(25.0) == 1.0
    assert T.correction_factor(15.0) == pytest.approx(0.8)


@pytest.mark.skipif(not (os.path.isfile(SENS) and os.path.isfile(TLDAT)), reason='real data not in the repo')
def test_real_survey_is_scaled_row_by_row(tmp_path):
    t = T.read_sensor_temperature(SENS)
    assert list(t.columns) == [0.15, 0.30, 0.50] and 10 < t.values.min() and t.values.max() < 30
    dst = tmp_path / 'x.tldat'
    Tq = T.correct_tldat(TLDAT, dst, t, pd.Timestamp('2023-10-17 15:37'))
    nel = int(open(TLDAT).readline().split()[0])
    ndat = int(open(TLDAT).read().split('\n')[nel + 2].split()[0])
    a = np.loadtxt(TLDAT, skiprows=nel + 4, max_rows=ndat)
    b = np.loadtxt(dst, skiprows=nel + 4, max_rows=ndat)
    assert a.shape == b.shape and len(Tq) == len(a)
    assert np.allclose(b[:, 9] / a[:, 9], T.correction_factor(Tq), rtol=1e-6)     # column r
    assert np.allclose(b[:, :9], a[:, :9]) and np.allclose(b[:, 11:], a[:, 11:])
